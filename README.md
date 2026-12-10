# cohere-transcribe-ui

A local web UI for the [Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) speech recognition models: [Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (450M) and Full (2B).

Here's [background on this project](https://simonwillison.net/2026/Dec/7/transcribe-2/) and [a video demo on YouTube](https://www.youtube.com/watch?v=Zru_YHvgCFM).

## Requirements

- Python 3.11+ (tested on 3.12, 3.14 and 3.15) and [uv](https://docs.astral.sh/uv/)
- `ffmpeg` on your `PATH`
- An Apple Silicon Mac or NVIDIA GPU is recommended; CPU works but is slower

## Install

The models need the `main` branch of `transformers` until the next release:

```bash
uv venv --python=3.12
uv pip install "transformers[torch,audio] @ git+https://github.com/huggingface/transformers" \
  starlette uvicorn python-multipart websockets
```

## Run

```bash
.venv/bin/python server.py
```

Then open http://127.0.0.1:8777/

This serves the Nano model only (a 0.9 GB download the first time).

Options:

- `--full` - also load the Full 2B model (a 4.3 GB download the first time). This adds a model picker and a *Compare models* button. The Full model loads in the background and becomes selectable when ready.
- `--host` - address to listen on (default `127.0.0.1`)
- `--port` - port to listen on (default `8777`)

## Using it

- **Transcribe a file**: drop an audio or video file on the page (or use *Choose file*), pick a language and mode (and a model, with `--full`), then click *Transcribe*.
- **Record**: *Record from microphone* records a clip, then transcribes it when you stop.
- **Live transcription**: transcribes as you speak. Text updates about every 0.3s, corrections flash, and text turns solid once committed after a pause.
- **Compare models** (with `--full`): runs Nano and Full on the same audio and highlights where the transcripts differ.
- With *Word timestamps* on, click any word (or table row) to play from that point. Download the result as SRT or JSON.

Language can be set or auto-detected; pick it explicitly for clips under about 4 seconds. *Verbatim* keeps fillers like "uh"; *Clean* removes them.

## Command line: files and URLs

`transcribe.py` transcribes a local file, or any URL [yt-dlp](https://github.com/yt-dlp/yt-dlp) understands (YouTube etc.), without the web UI:

```bash
brew install yt-dlp   # or: uv pip install yt-dlp
.venv/bin/python transcribe.py https://youtu.be/VIDEO_ID --model full --language en -o transcripts/
.venv/bin/python transcribe.py talk.mp4
```

It writes `NAME.txt` (one paragraph per window), `NAME.srt` (captions grouped by sentence and pause) and `NAME.json` (video metadata, per-window text and word timestamps). Long recordings are split into ~120 s windows (`--window`) at the quietest point near each boundary, so memory stays flat and progress is reported. Mode defaults to `clean` here. On an M4 Mac the Full model runs a 33-minute talk in about 90 s (~23x realtime).

## Using it from other devices

Browsers only allow microphone access over HTTPS (or on localhost). With [Tailscale](https://tailscale.com/), you can serve it over HTTPS to your tailnet:

```bash
tailscale serve --bg --https=8777 http://127.0.0.1:8777
```

Then open `https://<your-machine>.<your-tailnet>.ts.net:8777/`. Stop serving with `tailscale serve --https=8777 off`.

## License

Apache 2.0, see [LICENSE](LICENSE). The Cohere Transcribe 2 models are also released under Apache 2.0.

## Screenshot

![Screenshot of the Cohere Transcribe 2 web page after a live transcription. A dashed drop zone reads "Drop an audio or video file here" with Choose file, Record from microphone and Live transcription buttons. Below are dropdowns set to Model: Nano (450M), Language: Auto-detect and Mode: Verbatim (keep fillers), a checked Word timestamps box, and Transcribe and Compare models buttons. An audio player holds the 6-second recording, a status line reads "Live: 6.6s of audio, 1 committed segment(s)", and the transcript says "This is a quick demo of live transcription." Copy text, Download SRT and Download JSON buttons sit above a collapsed Details section and a Word timestamps table, which starts with a 1.28 second pause followed by "This" from 1.28 to 1.73 seconds, "is" from 1.81 to 1.95 and "a" from 1.95 to 2.07.](cohere-transcribe-ui.webp)
