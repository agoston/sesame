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
export SESAME_ENROLLED_WAV=enrolled_user.wav   # optional, enrolled voice sample
export SESAME_SECRET_PHRASE="open sesame"      # optional
```

Other optional overrides: `SESAME_SIMILARITY_THRESHOLD`, `SESAME_WHISPER_MODEL`, `SESAME_WHISPER_LANGUAGE` (empty = auto-detect),
`SESAME_WHISPER_COMPUTE_TYPE`, `SESAME_INFERENCE_THREADS`, `SESAME_TRIGGER_COOLDOWN_S`.

# Language

English is the default (`base.en` model, language `en`). For another language, switch to a multilingual Whisper model,
set the language code, and write the secret phrase in that language (any script):

```sh
export SESAME_WHISPER_MODEL=base         # multilingual; larger models (small, medium) are more accurate
export SESAME_WHISPER_LANGUAGE=hu        # ISO 639-1 code; empty value = auto-detect
export SESAME_SECRET_PHRASE="nyisd ki sézám"
```

The phrase is matched against the transcript case-insensitively, ignoring punctuation, as a substring.
Speaker verification is language-independent. If the phrase is not recognized, check what Whisper heard in the
`Voice matched ... heard='...'` log line and adapt the phrase to its spelling.

# Initialize wav files / enroll audio fragments

Record a few seconds of the owner speaking from the camera and save it as `enrolled_user.wav` (or point `SESAME_ENROLLED_WAV` at it):

```sh
ffmpeg -rtsp_transport tcp -i "$SESAME_RTSP_URL" -vn -sn -dn -c:a pcm_s16le enrolled_user.wav
```

# Run

```sh
uv run sesame.py
```
