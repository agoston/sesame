# Setup

Requires [`uv`](https://docs.astral.sh/uv/) and `ffmpeg` on `PATH`.

```sh
uv sync
```

Models are downloaded automatically on the first run (internet needed once), then work offline:

- Speaker model (`speechbrain/spkrec-ecapa-voxceleb`) and Whisper (`base.en`) go to the Hugging Face cache.
  The speaker model is also linked into `pretrained_models/`, relative to the working directory, so run from the project root.
- Silero VAD ships inside the `silero-vad` package.

Configuration via environment:

```sh
export SESAME_RTSP_URL=rtsp://USER:PASSWORD@CAMERA_IP:554/PATH   # required
export SESAME_HASS_WEBHOOK_URL=http://HASS_HOST:8123/api/webhook/ID  # required
export SESAME_ENROLLED_DIR=enrolled            # optional, one <name>.wav per user
export SESAME_SECRET_PHRASE="open sesame"      # optional, default passphrase
```

Other optional overrides: `SESAME_SIMILARITY_THRESHOLD` (default 0.45), `SESAME_WHISPER_MODEL`, `SESAME_WHISPER_LANGUAGE` (empty = auto-detect),
`SESAME_WHISPER_COMPUTE_TYPE`, `SESAME_INFERENCE_THREADS`, `SESAME_TRIGGER_COOLDOWN_S`.

# Language

English is the default (`base.en` model, language `en`). For another language, switch to a multilingual Whisper model,
set the language code, and write the passphrases in that language (any script):

```sh
export SESAME_WHISPER_MODEL=base         # multilingual; larger models (small, medium) are more accurate
export SESAME_WHISPER_LANGUAGE=hu        # ISO 639-1 code; empty value = auto-detect
export SESAME_SECRET_PHRASE="nyisd ki sézám"
```

A passphrase is matched against the transcript case-insensitively, ignoring punctuation, as a substring.
Speaker verification is language-independent. If the phrase is not recognized, check what Whisper heard in the
`heard='...'` in the log and adapt the phrase to its spelling.

# Enroll users

Each user is a `<name>.wav` in the enrolled directory (`enrolled/` by default). The file name is the user name.
Record 10+ seconds of the user speaking normally, ideally from the camera itself so the microphone and channel match:

```sh
mkdir -p enrolled
ffmpeg -rtsp_transport tcp -i "$SESAME_RTSP_URL" -t 15 -vn -sn -dn -c:a pcm_s16le enrolled/alice.wav
```

To give a user their own passphrase, put it in `enrolled/alice.txt` (UTF-8). Otherwise `SESAME_SECRET_PHRASE` applies.
Changes need a restart.

# How the gate decides

Every utterance that reaches verification gets exactly one log line:

- `GRANTED: alice (similarity 0.797) said their passphrase; heard='...'`: the gate opens.
- `DENIED: voice not recognized (closest: alice 0.192 < threshold 0.45)`: no enrolled voice is close enough.
- `DENIED: voice matches alice 0.710, carol 0.680 but their passphrase was not heard; heard='...'`: voice(s) matched, passphrase did not.

All users above the similarity threshold are candidates, and the transcript is checked against each candidate's own passphrase.
After a grant, `Gate opened` or `Gate NOT opened` (cooldown, webhook failure) reports the webhook outcome.
Raise `SESAME_SIMILARITY_THRESHOLD` if voices are confused; lower it if the owner is rejected (see the logged scores).
Very short sounds (under ~0.5 s of speech) are ignored without a log line.

# Run

```sh
uv run sesame.py
```
