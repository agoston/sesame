# Initialize wav files / enroll audio fragments

```sh
ffmpeg -rtsp_transport tcp -i "$SESAME_RTSP_URL" -vn -sn -dn -c:a pcm_s16le output.wav
```

# Run

There is a uv venv.
Run the project with `uv run sesame.py`.
