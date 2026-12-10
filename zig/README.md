# cohere-transcribe-server

The same web page as the [Python server](../README.md), served by a single 1.7 MB Zig binary with no Python or PyTorch. It runs the Cohere Transcribe 2 Nano model on Apple Silicon GPUs using [nanoattention](https://github.com/justrach/nanoattention), a Zig and Metal engine, and keeps the model loaded in memory.

It does file uploads, microphone recordings, live transcription and word timestamps. On an M5 Max it transcribes a 39 second clip in about 0.08 seconds.

## What you need

- An Apple Silicon Mac running macOS 15 or later
- [Zig](https://ziglang.org/download/) 0.17 (`brew install zig`). This was built and tested with 0.17.0.
- `ffmpeg` on your `PATH`, to decode uploads (`brew install ffmpeg`)

## Build

Zig projects are built with `zig build`, which reads [build.zig](build.zig) and fetches the dependencies listed in [build.zig.zon](build.zig.zon):

```bash
cd zig
zig build
```

This produces two programs in `zig-out/bin/`:

- `cohere-transcribe-server` - the web server
- `cohere` - nanoattention's command line tool, which converts the model and can also transcribe WAV files

The build is optimized by default. The page is compiled into the server from [../index.html](../index.html), so the binary doesn't need any other files apart from the model.

## Get the model

Download four files from [CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) on Hugging Face. They add up to 915 MB:

```bash
mkdir -p hf/alignment_tokenizer
for f in config.json tokenizer.json alignment_tokenizer/tokenizer.json model.safetensors; do
  curl -L -o hf/$f https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano/resolve/main/$f
done
```

Then convert them to nanoattention's format, which stores most of the weights as 8-bit numbers:

```bash
zig build convert -- hf cohere-transcribe-2.0-nano-q8
```

That takes a few seconds and writes a 530 MB folder:

- `model.safetensors` - the converted weights
- `config.json` - settings and the vocabulary
- `tokenizer.json` and `alignment_tokenizer.json` - only used for word timestamps

You can delete the `hf` folder afterwards.

## Run

```bash
zig-out/bin/cohere-transcribe-server --checkpoint cohere-transcribe-2.0-nano-q8
```

Then open http://127.0.0.1:8778/

Options:

- `--checkpoint DIR` - the converted model folder (required)
- `--port PORT` - port to listen on, default 8778
- `--host HOST` - address to listen on, default 127.0.0.1
- `--index PATH` - serve this file as the page in place of the built-in copy, useful when editing `index.html`

Browsers only allow microphone access over HTTPS or on localhost. See [Using it from other devices](../README.md#using-it-from-other-devices) for serving it to your other devices with Tailscale.

## Other build steps

- `zig build run -- --checkpoint cohere-transcribe-2.0-nano-q8` - build and start the server
- `zig build test` - run the server's tests and nanoattention's Cohere tests, which need the GPU
- `zig build -Doptimize=debug` - a debug build, which transcribes many times more slowly

The `cohere` tool can transcribe a 16 kHz WAV file directly:

```bash
zig-out/bin/cohere transcribe cohere-transcribe-2.0-nano-q8 clip.wav --timestamps --json
```

## How it works

- [src/main.zig](src/main.zig) - the HTTP server: the page, `/info`, `/transcribe` for uploads and the `/live` WebSocket
- [src/live.zig](src/live.zig) - live transcription: finds pauses, re-transcribes the current segment as you speak and commits it when you stop
- [src/engine.zig](src/engine.zig) - loads the model once and runs one transcription at a time
- [src/decode.zig](src/decode.zig) - pipes uploads through `ffmpeg` to get 16 kHz mono audio
- [src/form.zig](src/form.zig) and [src/text.zig](src/text.zig) - multipart form parsing and text helpers

Word timestamps aren't in nanoattention 0.3.77, so this builds against [a fork that adds them](https://github.com/simonw/nanoattention/tree/cohere-word-timestamps). The fork keeps the model's alignment weights during conversion and ports the alignment code from the `transformers` library to Zig. Compared with the PyTorch version on 1,935 words in 14 languages, 10 words differed by more than 10 ms and the largest difference was 80 ms.

## Limits

- Apple Silicon only, because the model runs on Metal.
- It serves the Nano model only, not the larger 2B model.
- Every upload goes through `ffmpeg`, including WAV files. Live transcription doesn't use it.
