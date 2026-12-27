"""Continuous RTSP voice-authenticated gate controller.

Architecture:
    RtspAudioStream (ffmpeg) ─▶ UtteranceSegmenter (Silero VAD, capture thread)
                                        │ bounded queue (latest-wins)
                                        ▼
                            VoiceAuthenticator (ECAPA-TDNN ─▶ Whisper, worker thread)
                                        │
                                        ▼
                            GateTrigger (Home Assistant webhook + cooldown)
"""

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
import logging
import os
from pathlib import Path
import queue
import re
import signal
import subprocess
import threading
import time
from types import FrameType
from typing import Any, Final
import unicodedata

from faster_whisper import WhisperModel
import numpy as np
import numpy.typing as npt
import requests
from silero_vad import load_silero_vad
from speechbrain.inference.speaker import EncoderClassifier
import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

# Silero VAD requires exact 512-sample windows at 16 kHz (32 ms/frame);
# ECAPA-TDNN and Whisper share the same 16 kHz rate, eliminating runtime resampling.
SAMPLE_RATE: Final[int] = 16_000
CHUNK_SAMPLES: Final[int] = 512
CHUNK_BYTES: Final[int] = CHUNK_SAMPLES * 2
INT16_SCALE: Final[np.float32] = np.float32(1.0 / 32768.0)

_SEPARATORS_RE: Final[re.Pattern[str]] = re.compile(r"[\W_]+")


@dataclass(frozen=True, slots=True)
class Config:
    # repr=False: both URLs embed secrets and must not leak through logged configs.
    rtsp_url: str = field(repr=False)
    hass_webhook_url: str = field(repr=False)
    # One <name>.wav per user, with an optional <name>.txt holding that user's own passphrase.
    enrolled_dir: Path = Path("enrolled")
    # Passphrase for users without a <name>.txt.
    secret_phrase: str = "open sesame"
    # Cosine similarity of ECAPA voiceprints. On 8 kHz speech, short genuine utterances score
    # ~0.5-0.9 and other voices stay below ~0.3. The passphrase is a second factor, so the
    # threshold favors not locking out the owner. Tune from the scores in the log.
    similarity_threshold: float = 0.45
    vad_threshold: float = 0.5
    # 8 chunks (256 ms) preserves soft onset consonants/vowels spoken before VAD crosses threshold.
    pre_roll_chunks: int = 8
    end_silence_chunks: int = 25
    # Retain a brief tail for Whisper context without diluting ECAPA-TDNN pooling with street noise.
    trailing_pad_chunks: int = 4
    min_speech_chunks: int = 16
    # Hard ceiling bounds RAM and prevents continuous wind/rain from starving Whisper.
    max_utterance_chunks: int = 188
    # English-only models skip multilingual head overhead. For other languages use a multilingual
    # model (e.g. "base") and set the language, or None to auto-detect.
    whisper_model: str = "base.en"
    whisper_language: str | None = "en"
    # Pre-AVX2 CPUs (e.g. Ivy Bridge i5-3570K) lack fast int8 SIMD; benchmark float32 vs int8 locally.
    whisper_compute_type: str = "float32"
    # Reserve 1 physical core on a 4-core/4-thread CPU for ffmpeg demuxing and real-time ONNX VAD.
    inference_threads: int = 3
    # Prevents acoustic echo or quick repetition from double-pulsing a toggle-style gate relay.
    trigger_cooldown_s: float = 15.0
    rtsp_timeout_us: int = 5_000_000
    reconnect_initial_delay_s: float = 2.0
    reconnect_max_delay_s: float = 30.0
    webhook_timeout_s: float = 3.0
    speaker_model_source: str = "speechbrain/spkrec-ecapa-voxceleb"
    speaker_model_dir: Path = Path("pretrained_models/spkrec-ecapa-voxceleb")

    @classmethod
    def from_env(cls) -> Config:
        """Load secrets from environment to keep credentials out of source control and logs."""
        rtsp_url = os.environ.get("SESAME_RTSP_URL", "").strip()
        webhook_url = os.environ.get("SESAME_HASS_WEBHOOK_URL", "").strip()
        if not rtsp_url or not webhook_url:
            raise ValueError(
                "SESAME_RTSP_URL and SESAME_HASS_WEBHOOK_URL environment variables must be set."
            )
        overrides = {
            name: parse(os.environ[var])
            for name, parse in _ENV_OVERRIDES.items()
            if (var := f"SESAME_{name.upper()}") in os.environ
        }
        return cls(rtsp_url=rtsp_url, hass_webhook_url=webhook_url, **overrides)


# Field defaults live only on Config; these fields can be overridden via SESAME_<FIELD>.
_ENV_OVERRIDES: Final[dict[str, Callable[[str], Any]]] = {
    "enrolled_dir": Path,
    "secret_phrase": str,
    "similarity_threshold": float,
    "whisper_model": str,
    "whisper_language": lambda value: value.strip() or None,
    "whisper_compute_type": str,
    "inference_threads": int,
    "trigger_cooldown_s": float,
}


def normalize_phrase(text: str) -> str:
    """Language-neutral form: case-folded, composed Unicode, punctuation runs collapsed to spaces.
    Hyphenated outputs then still match spaced passphrases.
    """
    return _SEPARATORS_RE.sub(" ", unicodedata.normalize("NFKC", text).casefold()).strip()


def _elapsed_ms(started_at: float) -> float:
    return (time.monotonic() - started_at) * 1000.0


def pcm_to_float(raw_pcm: bytes) -> npt.NDArray[np.float32]:
    return np.frombuffer(raw_pcm, dtype=np.int16).astype(np.float32) * INT16_SCALE


def load_pcm_via_ffmpeg(audio_path: Path) -> npt.NDArray[np.float32]:
    """Decode enrolled audio via ffmpeg rather than torchaudio.load.

    This guarantees mono downmixing, matches the live RTSP resampler and 16-bit quantization path,
    and avoids TorchAudio 2.9+ TorchCodec backend dependency issues.
    """
    if not audio_path.is_file():
        raise FileNotFoundError(f"Enrolled speaker audio not found: {audio_path}")

    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(audio_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(SAMPLE_RATE),
        "-ac",
        "1",
        "-f",
        "s16le",
        "pipe:1",
    ]
    completed = subprocess.run(cmd, capture_output=True, check=False)
    if completed.returncode != 0:
        stderr_msg = completed.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg failed decoding {audio_path}: {stderr_msg}")
    if not completed.stdout:
        raise ValueError(f"Enrolled audio produced no PCM samples: {audio_path}")
    return pcm_to_float(completed.stdout)


class UtteranceSegmenter:
    """Stateful VAD segmenter: groups 32 ms chunks into utterances with pre-roll and trailing pad."""

    def __init__(self, vad_model: Any, config: Config) -> None:
        if config.max_utterance_chunks <= config.pre_roll_chunks + config.end_silence_chunks:
            raise ValueError("max_utterance_chunks must exceed pre_roll_chunks + end_silence_chunks.")

        self._vad = vad_model
        self._config = config
        self._pre_roll: deque[npt.NDArray[np.float32]] = deque(maxlen=config.pre_roll_chunks)
        # Non-empty exactly while an utterance is in progress.
        self._utterance: list[npt.NDArray[np.float32]] = []
        self._speech_chunks = 0
        self._silence_chunks = 0

    def reset(self) -> None:
        """Clear buffered audio and Silero's internal RNN state across stream discontinuities."""
        self._vad.reset_states()
        self._clear()

    def process_pcm_chunk(self, raw_pcm: bytes) -> npt.NDArray[np.float32] | None:
        chunk = pcm_to_float(raw_pcm)
        speech_prob = float(self._vad(torch.from_numpy(chunk), SAMPLE_RATE).item())
        is_speech = speech_prob >= self._config.vad_threshold

        if not self._utterance:
            if not is_speech:
                self._pre_roll.append(chunk)
                return None
            self._utterance.extend(self._pre_roll)
            self._pre_roll.clear()

        self._utterance.append(chunk)
        if is_speech:
            self._speech_chunks += 1
            self._silence_chunks = 0
        else:
            self._silence_chunks += 1

        if (
            self._silence_chunks >= self._config.end_silence_chunks
            or len(self._utterance) >= self._config.max_utterance_chunks
        ):
            return self._finalize_utterance()
        return None

    def _finalize_utterance(self) -> npt.NDArray[np.float32] | None:
        trimmed_silence = max(0, self._silence_chunks - self._config.trailing_pad_chunks)
        kept = self._utterance[: len(self._utterance) - trimmed_silence]
        has_enough_speech = self._speech_chunks >= self._config.min_speech_chunks
        utterance = np.concatenate(kept) if has_enough_speech else None
        self._clear()
        return utterance

    def _clear(self) -> None:
        self._pre_roll.clear()
        self._utterance.clear()
        self._speech_chunks = 0
        self._silence_chunks = 0


@dataclass(frozen=True, slots=True, eq=False)
class EnrolledUser:
    name: str
    phrase: str  # normalized
    embedding: torch.Tensor


class VoiceAuthenticator:
    """Two-stage verifier: cheap ECAPA-TDNN voiceprint gate before heavier Whisper ASR."""

    def __init__(self, config: Config) -> None:
        self._config = config
        logger.info("Loading speaker verification model...")
        self._speaker_model = EncoderClassifier.from_hparams(
            source=config.speaker_model_source,
            savedir=str(config.speaker_model_dir),
            run_opts={"device": "cpu"},
        )
        self._users = self._load_users()
        logger.info(
            "Enrolled %d user(s): %s.", len(self._users), ", ".join(user.name for user in self._users)
        )

        logger.info(
            "Loading Whisper model '%s' (compute_type=%s, threads=%d)...",
            config.whisper_model,
            config.whisper_compute_type,
            config.inference_threads,
        )
        self._whisper = WhisperModel(
            config.whisper_model,
            device="cpu",
            compute_type=config.whisper_compute_type,
            cpu_threads=config.inference_threads,
        )

    def _load_users(self) -> list[EnrolledUser]:
        wavs = sorted(self._config.enrolled_dir.glob("*.wav"))
        if not wavs:
            raise FileNotFoundError(f"No enrolled <name>.wav files in {self._config.enrolled_dir}")

        users = []
        for wav in wavs:
            phrase_file = wav.with_suffix(".txt")
            raw_phrase = (
                phrase_file.read_text(encoding="utf-8")
                if phrase_file.is_file()
                else self._config.secret_phrase
            )
            phrase = normalize_phrase(raw_phrase)
            if not phrase:
                raise ValueError(f"Passphrase for '{wav.stem}' must contain at least one letter or digit.")
            users.append(EnrolledUser(wav.stem, phrase, self._embed(load_pcm_via_ffmpeg(wav))))
        return users

    def _embed(self, audio: npt.NDArray[np.float32]) -> torch.Tensor:
        with torch.inference_mode():
            tensor = torch.from_numpy(audio).unsqueeze(0)
            embedding = self._speaker_model.encode_batch(tensor).reshape(-1)
            # Pre-normalizing reduces runtime cosine similarity to a single dot product.
            return F.normalize(embedding, dim=0)

    def verify(self, audio: npt.NDArray[np.float32]) -> bool:
        """Open only if a voice-matching user's own passphrase is heard.

        Voice is checked first to avoid running Whisper on passersby. Several users may pass the
        voice threshold (similar voices), so the transcript is tried against every such user.
        """
        started_at = time.monotonic()
        threshold = self._config.similarity_threshold
        embedding = self._embed(audio)
        scores = [(user, float(torch.dot(user.embedding, embedding))) for user in self._users]
        candidates = sorted(
            ((user, score) for user, score in scores if score >= threshold),
            key=lambda candidate: candidate[1],
            reverse=True,
        )
        if not candidates:
            closest, closest_score = max(scores, key=lambda candidate: candidate[1])
            logger.info(
                "DENIED: voice not recognized (closest: %s %.3f < threshold %.2f) [%.0f ms]",
                closest.name,
                closest_score,
                threshold,
                _elapsed_ms(started_at),
            )
            return False

        transcript = self._transcribe(audio)
        voices = ", ".join(f"{user.name} {score:.3f}" for user, score in candidates)
        # Substring, not word-boundary, match: scripts like Chinese or Japanese have no word spaces.
        for user, score in candidates:
            if user.phrase in transcript:
                logger.info(
                    "GRANTED: %s (similarity %.3f) said their passphrase; heard='%s' [%.0f ms]",
                    user.name,
                    score,
                    transcript,
                    _elapsed_ms(started_at),
                )
                return True

        logger.info(
            "DENIED: voice matches %s but their passphrase was not heard; heard='%s' [%.0f ms]",
            voices,
            transcript,
            _elapsed_ms(started_at),
        )
        return False

    def _transcribe(self, audio: npt.NDArray[np.float32]) -> str:
        # Do not pass initial_prompt=secret_phrase: Whisper hallucinates prompt words on noise.
        segments, _ = self._whisper.transcribe(
            audio,
            language=self._config.whisper_language,
            beam_size=1,
            temperature=0.0,
            without_timestamps=True,
        )
        return normalize_phrase(" ".join(segment.text for segment in segments))


class GateTrigger:
    """Rate-limited Home Assistant webhook client."""

    def __init__(self, config: Config) -> None:
        self._webhook_url = config.hass_webhook_url
        self._timeout_s = config.webhook_timeout_s
        self._cooldown_s = config.trigger_cooldown_s
        self._last_trigger_monotonic: float = float("-inf")

    def trigger(self) -> None:
        now = time.monotonic()
        elapsed = now - self._last_trigger_monotonic
        if elapsed < self._cooldown_s:
            logger.info(
                "Gate NOT opened: cooldown active (%.1fs remaining).",
                self._cooldown_s - elapsed,
            )
            return

        try:
            requests.post(self._webhook_url, timeout=self._timeout_s).raise_for_status()
        except requests.RequestException as exc:
            logger.error("Gate NOT opened: Home Assistant webhook failed: %s", exc)
            return

        self._last_trigger_monotonic = now
        logger.info("Gate opened: webhook accepted.")


class RtspAudioStream:
    """Manages an audio-only ffmpeg child process with explicit teardown to prevent zombies."""

    def __init__(self, config: Config) -> None:
        self._cmd: Final[list[str]] = [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-rtsp_transport",
            "tcp",
            # The RTSP demuxer's own socket timeout; forces exit on half-open TCP sockets when a
            # camera silently drops offline. Generic -rw_timeout is not honored by this demuxer.
            "-timeout",
            str(config.rtsp_timeout_us),
            "-fflags",
            "nobuffer",
            "-flags",
            "low_delay",
            "-i",
            config.rtsp_url,
            # Drop video/subtitle/data tracks so the CPU never touches H.264/H.265 decoding.
            "-vn",
            "-sn",
            "-dn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            str(SAMPLE_RATE),
            "-ac",
            "1",
            "-f",
            "s16le",
            "pipe:1",
        ]
        self._process: subprocess.Popen[bytes] | None = None

    def start(self) -> subprocess.Popen[bytes]:
        # Inherit stderr instead of piping it so ffmpeg error bursts never deadlock a full pipe.
        proc = subprocess.Popen(
            self._cmd,
            stdout=subprocess.PIPE,
            bufsize=CHUNK_BYTES * 16,
        )
        self._process = proc
        return proc

    def terminate(self) -> None:
        """Signal-handler-safe: only signals ffmpeg, so the blocked read() hits EOF and returns.

        Closing stdout here would raise a reentrant-call error, as the handler interrupts read()
        on the same thread. No lock either: a handler contending on it would deadlock.
        """
        proc = self._process
        if proc is not None and proc.poll() is None:
            proc.terminate()

    def stop_active(self) -> None:
        """Terminate and reap the active ffmpeg child. Capture thread only."""
        proc = self._process
        self._process = None
        if proc is None:
            return

        if proc.stdout is not None:
            proc.stdout.close()

        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        else:
            proc.wait()


class GateVoiceController:
    """Coordinates capture and inference threads with graceful shutdown semantics."""

    def __init__(self, config: Config) -> None:
        self._config = config
        self._stop_event = threading.Event()
        # Small bounded queue guarantees real-time responsiveness; older utterances are evicted.
        self._utterances: queue.Queue[npt.NDArray[np.float32] | None] = queue.Queue(maxsize=2)
        self._stream = RtspAudioStream(config)

        # Prevent PyTorch OpenMP threads from oversubscribing the 4 cores alongside CTranslate2.
        torch.set_num_threads(config.inference_threads)
        torch.set_num_interop_threads(1)

        logger.info("Loading Silero VAD (ONNX runtime)...")
        self._segmenter = UtteranceSegmenter(load_silero_vad(onnx=True), config)
        self._authenticator = VoiceAuthenticator(config)
        self._trigger = GateTrigger(config)

    def stop(self) -> None:
        self._stop_event.set()
        self._stream.terminate()

    def run(self) -> None:
        worker = threading.Thread(target=self._inference_loop, name="voice-worker", daemon=False)
        worker.start()
        try:
            self._capture_loop()
        finally:
            self._stop_event.set()
            self._stream.stop_active()
            self._put_latest(None)
            worker.join(timeout=10.0)

    def _capture_loop(self) -> None:
        delay_s = self._config.reconnect_initial_delay_s
        logger.info("Listening to gate RTSP audio stream...")

        while not self._stop_event.is_set():
            proc = self._stream.start()
            stdout = proc.stdout
            if stdout is None:
                self._stream.stop_active()
                raise RuntimeError("ffmpeg started without a stdout pipe.")

            stream_started_at = time.monotonic()
            try:
                while not self._stop_event.is_set():
                    raw_chunk = stdout.read(CHUNK_BYTES)
                    if len(raw_chunk) < CHUNK_BYTES:
                        break

                    utterance = self._segmenter.process_pcm_chunk(raw_chunk)
                    if utterance is not None:
                        self._put_latest(utterance)
            finally:
                self._stream.stop_active()
                self._segmenter.reset()

            if self._stop_event.is_set():
                break

            # Reset exponential backoff once a stream stayed healthy long enough to prove connectivity.
            if time.monotonic() - stream_started_at > 30.0:
                delay_s = self._config.reconnect_initial_delay_s

            logger.warning("RTSP stream dropped. Reconnecting in %.1fs...", delay_s)
            self._stop_event.wait(delay_s)
            delay_s = min(delay_s * 2.0, self._config.reconnect_max_delay_s)

    def _put_latest(self, item: npt.NDArray[np.float32] | None) -> None:
        """Enqueue, evicting the oldest entry when full. Single producer, so this terminates."""
        while True:
            try:
                self._utterances.put_nowait(item)
                return
            except queue.Full:
                try:
                    self._utterances.get_nowait()
                    logger.warning("Inference queue full; dropped oldest entry.")
                except queue.Empty:
                    pass

    def _inference_loop(self) -> None:
        while True:
            utterance = self._utterances.get()
            if utterance is None or self._stop_event.is_set():
                return

            try:
                if self._authenticator.verify(utterance):
                    self._trigger.trigger()
            except Exception:
                # A dead worker would leave capture running with nobody consuming; keep serving.
                logger.exception("Utterance verification failed.")


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(threadName)s] %(message)s",
    )
    config = Config.from_env()
    controller = GateVoiceController(config)

    def _handle_shutdown(signum: int, _frame: FrameType | None) -> None:
        logger.info("Received signal %d; shutting down...", signum)
        controller.stop()

    signal.signal(signal.SIGINT, _handle_shutdown)
    signal.signal(signal.SIGTERM, _handle_shutdown)

    controller.run()


if __name__ == "__main__":
    main()