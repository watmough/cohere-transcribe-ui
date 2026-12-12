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

## Summarize with a local LLM (Qwen via Ollama)

`summarize.py` turns a `transcribe.py` JSON into a Markdown report: a summary, timestamped key points, decisions, action items, open questions, quotes, the full transcript (collapsed), and, with `--video`, **screenshots of key moments embedded as base64 JPEGs**, so the `.md` is a single self-contained file. It uses only the standard library (plus numpy, if present, to pick the sharpest frame within a few seconds of each moment, which matters for handheld recordings).

**One-time model setup**, on whichever machine has the GPU:

```bash
curl -fsSL https://ollama.com/install.sh | sh     # or the macOS app
ollama pull qwen3.8:27b                            # ~17 GB, Q4_K_M; needs ~20 GB of GPU/unified memory
# Make sure the context window is large enough for a long transcript (an hour of speech is ~15K tokens).
# Recent Ollama sizes it from available VRAM; `ollama ps` shows the CONTEXT. To force it:
sudo systemctl edit ollama   # add: [Service]  Environment="OLLAMA_CONTEXT_LENGTH=65536"
```

**Transcribe and summarize a video:**

```bash
.venv/bin/python transcribe.py meeting.mov --model full -o transcripts/
.venv/bin/python summarize.py transcripts/meeting.json --video meeting.mov --ssh gpu-box \
    --context "Weekly product meeting about X" \
    --glossary "Petrel (heard as 'Patrol'), SEG-Y, Alice, Bob"
# -> meeting.md (next to the video) and meeting.summary.json
```

- `--ssh HOST` opens an SSH tunnel to Ollama on `HOST` (which only listens on localhost by default) for the length of the run. Leave it off if the model runs locally.
- `--api-base`, `--model` (or `SUMMARY_API_BASE`, `SUMMARY_MODEL`) point it at any OpenAI-compatible server: Ollama, llama.cpp `llama-server`, vLLM, LM Studio. `--api-key-env` names an env var holding a key, if one is needed.
- `--glossary` is the most useful option. Speech recognition mangles product names, people and jargon, and listing them (optionally with how they were mis-heard) lets the model correct them in its own wording. Quotes stay verbatim.
- `--image-dir DIR` writes the screenshots as JPEG files in `DIR` (relative to the report) and links them instead of embedding base64. Use it for reports that will be viewed on GitHub, which strips `data:` images when it renders Markdown. Embedded base64 (the default) suits a single file to keep or share locally, and renders in VS Code, Obsidian, Typora and browsers.
- `--context` says what the recording is; `--moments N` sets the number of screenshots; `--width` sets their size; `--no-transcript` leaves out the transcript.
- `--from-json` re-renders the report from the saved `NAME.summary.json` without calling the model, e.g. after changing `--width` or `--no-transcript`.

On an AMD Ryzen AI Max (Strix Halo) box, Qwen 3.8 27B takes about 2-3 minutes to summarize a 20-minute meeting (~6K prompt tokens, ~4K output tokens including reasoning).

## Summarize service and bookmarklet

`service.py` puts both scripts behind a small web service for your home network. A **bookmarklet** in any browser (Chrome, Edge, Firefox, Safari, including on iPhone and iPad) sends it whatever you're looking at:

- **selected text** → summarized directly;
- a **playing video or audio** → its page (or the media file itself) is downloaded, transcribed and summarized, with key-moment screenshots (repeats, such as a podcast's still image, are left out). The model also picks a headline quote; the frame at that moment becomes a cover picture beside the summary, and quotes come before the key points;
- otherwise the **page URL** → a video site (anything yt-dlp handles, e.g. YouTube) is treated as media, and any other page has its article text extracted and summarized;
- a page with **no web address the server can open** (e.g. a video file opened in the browser) → an upload page.

You can also **upload a recording** from the home page.

**When a site won't let the server download** (YouTube's *"Sign in to confirm you're not a bot"*, private, members-only, age-restricted or region-locked videos, unsupported sites), the job page explains what happened in plain words and walks you through getting the file yourself: the site's own download option, or a ready-to-copy `yt-dlp` command for your computer, which can use your browser's sign-in. Dropping the file on that page continues the same summary, keeping its title and link. A *Try again* button re-runs the server download later; bot-check blocks usually clear within a day.

A new tab shows progress, then the report with links to the **Markdown** (images embedded), **JSON**, **PDF**, transcript (`.json`, `.srt`, `.txt`) and an HTML view. Jobs run one at a time and survive restarts.

**Install** on the machine with the GPU (Linux shown; macOS works the same apart from the systemd step):

```bash
git clone https://github.com/watmough/cohere-transcribe-ui.git && cd cohere-transcribe-ui
uv venv --python=3.13
uv pip install "transformers[audio] @ git+https://github.com/huggingface/transformers" -r requirements-service.txt
# AMD GPUs: replace torch/torchaudio with a *matched* ROCm pair (word timestamps need torchaudio's
# compiled forced_align, which must match torch exactly; the PyPI torchaudio is a CUDA build).
# Tested on a Ryzen AI Max+ 395 / Radeon 8060S (gfx1151): ~25 bf16 TFLOPS.
uv pip install --reinstall-package torch --reinstall-package torchaudio \
    "torch==2.11.0+rocm7.2" "torchaudio==2.11.0+rocm7.2" --index-url https://download.pytorch.org/whl/rocm7.2
sh deploy/install-service.sh        # systemd user service; creates ~/.config/media-summarizer/env
```

Set `SUMMARIZER_EMAIL_PATTERN` in that env file and restart (`systemctl --user restart media-summarizer`); until then every page shows a setup page saying what's missing. Open `http://<host>:8537/` and sign in with your email address, then drag **📝 Summarize** from the top of the home page to the bookmarks bar (*How it works and how to install it* under it has per-browser steps). Your summaries are listed in a sidebar on every page, and each tab's icon shows the summary's status (amber running, green done, red failed). To tidy the list without deleting anything, **hide** a summary (the eye button in its toolbar, or on the sidebar item when you hover over it): it moves to a collapsed *Hidden* section at the bottom, where it can be restored. **Share ▾** opens an email draft in your mail app (`mailto:`) with the summary as text, or downloads the PDF and opens a shorter draft for you to drag it into. `mailto:` links can't attach files, and the browser share sheet that can needs HTTPS.

**Accounts.** Signing in asks only for an email address. If the whole address (case-insensitive) matches `SUMMARIZER_EMAIL_PATTERN`, the account is created on first use and you go straight to your summaries; use the same address on another computer to see them there. Each summary belongs to the account that made it, and other accounts can't list, open, download, retry or delete it (to them it looks missing). The account menu at the top right shows who's signed in and has **Sign out**. Sessions are a signed cookie that lasts 400 days and survives restarts (the key is in `signing.key` in the data folder); removing an address from `users.json`, or changing the pattern so it no longer matches, signs that account out everywhere. Summaries made before accounts existed go to the first account created.

Examples: `'[^@]+@example\.com'` (anyone at one domain) or `'you@example\.com|partner@example\.org'` (exact addresses). Keep the single quotes in the env file: systemd strips backslashes from unquoted values. A pattern that is missing, invalid, or so broad it accepts a made-up address like `nobody@example.invalid` (`.*`, `.+@.+`) is refused, and the service shows the setup page instead.

> **No email verification.** Anyone who can reach the server and types an allowed address gets that account. That's reasonable on a home network with a tight pattern; a public service needs a sign-in link emailed to the address (or a real identity provider), rate limiting and HTTPS.

**Upload pre-check** (on by default; `SUMMARIZER_UPLOAD_PRECHECK=0` turns it off). Uploads are screened for sexual content in two stages, and `/api/upload` only accepts a file with a ticket from the first:

1. **In the browser**, before uploading, the page hashes the file (SHA-256, streamed with the vendored [hash-wasm](static/hash-wasm/README), since `crypto.subtle` needs HTTPS and reads whole files into memory). It then opens the file in a hidden `<video>` and grabs small frames at **random times the server picks**. The server classifies those frames and, if they pass, issues a **signed, single-use ticket** bound to the file's hash and size and the browser session, valid for 15 minutes. Most rejections happen here, before the file is uploaded.
2. **On the server**, after the upload, the bytes must hash to the ticket's value. The file is then decoded with PyAV (whose bundled FFmpeg handles iPhone HEVC), and the frames at the sampled times must match the browser's by perceptual hash; Chrome and PyAV frames differ by 0-4 bits of 64, while a decoy from elsewhere in the same talk differs by 8-26. More frames at times the browser never saw are classified too. A file that fails is deleted. One the server can't decode is rejected; one the browser can't decode is uploaded without sample frames and gets the full server check.

The classifier is [Falconsai/nsfw_image_detection](https://huggingface.co/Falconsai/nsfw_image_detection) (Apache-2.0) by default, run on the GPU. It's a filter, not proof: expect some false positives (swimwear, medical, art) and misses, and tune it on your own material. Each decision is logged as an `"audit"` JSON line in the service log (`journalctl --user -u media-summarizer | grep audit`). Audio-only files have no frames and are not screened. This is a rehearsal and a first line of defence, not a complete moderation system: a public service also needs hash matching for known abuse material, reporting, and human review.

**Configuration** is only through environment variables, kept in `~/.config/media-summarizer/env` (mode 600, outside the repo). [`deploy/media-summarizer.env.example`](deploy/media-summarizer.env.example) documents them all:

| Variable | Default | Purpose |
|---|---|---|
| `SUMMARIZER_HOST` / `SUMMARIZER_PORT` | `127.0.0.1` / `8537` | Listen address. Use `0.0.0.0` for the LAN |
| `SUMMARIZER_EMAIL_PATTERN` | **required** | Regular expression the whole email address must match to sign in (see Accounts). Without a usable one the service shows a setup page |
| `SUMMARIZER_PUBLIC_URL` | as browsed | Base URL baked into the bookmarklet |
| `SUMMARY_API_BASE`, `SUMMARY_MODEL`, `SUMMARY_API_KEY`, `SUMMARY_EFFORT` | Ollama, `qwen3.8:27b` | Summary model (any OpenAI-compatible server) |
| `SUMMARIZER_ASR_MODEL` | `full` | `nano` or `full` speech model |
| `SUMMARIZER_MAX_MINUTES` | `180` | Longest media accepted |
| `SUMMARIZER_MAX_UPLOAD_MB` | `4096` | Largest file upload |
| `SUMMARIZER_UPLOAD_PRECHECK` | `1` | Screen uploads (see above); `0` to turn off |
| `SUMMARIZER_NSFW_MODEL`, `SUMMARIZER_NSFW_LABELS`, `SUMMARIZER_NSFW_THRESHOLD`, `SUMMARIZER_NSFW_MIN_FRAMES` | Falconsai model, `nsfw,porn,hentai`, `0.8`, `2` | Classifier, which of its labels count as unsafe, the score that flags a frame, and how many flagged frames reject a file |
| `SUMMARIZER_SIGNING_KEY` | generated, saved in the data folder | Key for sign-in cookies and upload tickets. Changing it signs everyone out |
| `SUMMARIZER_DATA`, `SUMMARIZER_KEEP_DAYS` | `~/.local/share/media-summarizer`, `30` | Job storage and retention |
| `SUMMARIZER_YTDLP_JS_RUNTIME`, `SUMMARIZER_YTDLP_COOKIES` | first of deno/node/bun; none | yt-dlp JavaScript runtime (needed for YouTube) and optional cookies file |

**Re-rendering:** `python service.py --rerender all` (or job IDs) rebuilds finished summaries' Markdown, HTML and PDF from their saved files, e.g. after upgrading, without downloading or calling the model again; restart the service afterwards.

**API**: `POST /api/jobs` with JSON `{"url": …}` or `{"selection": …, "url": …}` (optional `context`, `glossary`), then `GET /api/jobs/{id}` until `status` is `done`; files are at `/jobs/{id}/files/{name}`. Uploads: `POST /api/upload` with the file as the raw body and an `X-Summarizer-Upload` header holding URL-encoded JSON (`name`, optional `url`, `title`, `context`, `glossary`); with the pre-check on, first `POST /api/precheck` (`sha256`, `size`, `duration`, `video`), then `POST /api/precheck/{challenge}/frames` with base64 JPEGs at the returned `times`, and send the returned ticket as `X-Upload-Ticket`; `POST /api/jobs/{id}/upload` adds a file to a failed job. A failed job's `error_kind` (`blocked`, `signin`, `geo`, `unsupported`, `download`, `decode`) says why; `POST /api/jobs/{id}/retry` (header `X-Requested-With: summarizer`) runs it again.

**Notes and limits**
- The bookmarklet opens a new tab and passes the page URL, title, playback position and selection in the URL *fragment*, which browsers never send to the server, so nothing ends up in logs or proxies. The new tab then submits it with a same-origin `POST`. That avoids the mixed-content and CORS blocks a bookmarklet on an HTTPS page would hit when calling an HTTP LAN service directly.
- Bookmarklets don't run on the browser's own pages (new tab, settings, some built-in PDF viewers).
- Videos inside cross-site embeds (e.g. a YouTube player in a blog post) aren't visible to the bookmarklet, so open the video's own page. The server can't fetch pages behind a sign-in; select the text instead.
- Reports are rendered with raw HTML disabled and served with a no-script Content Security Policy, because summaries of arbitrary pages are untrusted text.
- **Terms of service:** downloading from YouTube and some other sites is against their terms except where they offer a download. This is a personal tool; check the terms of the sites you use it with, and don't expose it publicly.
- Fedora's `ffmpeg-free` can't decode HEVC, so screenshots from iPhone videos are skipped; the audio still works. Install `ffmpeg` from RPM Fusion for HEVC.

## Worked example: transcribe a talk, summarize it with a local LLM

As an end-to-end test, the two scripts were run on Erik Meijer's talk [*The AI Chop Shop: Everything You Ship Will Be Stolen*](https://youtu.be/JCUUAS0cEDc) (AI Native Dev, 33 min). Transcription and summary both ran locally. The result is **[examples/erik-meijer-ai-chop-shop.md](examples/erik-meijer-ai-chop-shop.md)**: a summary, timestamped key points, follow-ups, open questions and quotes, plus 8 slide screenshots (stored as JPEGs in `examples/erik-meijer-ai-chop-shop/`, because GitHub won't display base64-embedded images).

```bash
.venv/bin/python transcribe.py https://youtu.be/JCUUAS0cEDc --model full --language en -o transcripts/
yt-dlp -f "bv*[height<=720][ext=mp4]+ba[ext=m4a]" -o talk.mp4 https://youtu.be/JCUUAS0cEDc   # only for screenshots
.venv/bin/python summarize.py transcripts/JCUUAS0cEDc.json --video talk.mp4 --ssh gpu-box \
    -o examples/erik-meijer-ai-chop-shop.md --image-dir erik-meijer-ai-chop-shop --width 800 --no-transcript \
    --context "Conference talk by Erik Meijer at AI Native Dev. The video shows the speaker and his slides." \
    --glossary "Erik Meijer, Futamura projections, partial evaluation, GraalVM, Truffle, Anthropic, Claude Cowork, Postgres, MNIST"
```

**Pipeline**

1. **Transcribe** (Apple M4, MPS): `transcribe.py` downloaded the audio with yt-dlp, split it into 17 windows of about 2 minutes, and transcribed it in **87 s (~23x realtime)**. The result was 4,790 words, with punctuation and word-level SRT timings.
2. **Summarize** (Linux, AMD Ryzen AI Max / ROCm): `summarize.py` sent the timestamped transcript through an SSH tunnel to **Qwen 3.8 27B** (Q4_K_M) served by Ollama. It asked for structured JSON, and for each key moment it took the sharpest frame within a few seconds of the chosen time. The run took **148 s** (9.7K prompt tokens, 3.3K output tokens). The screenshots land on the slides being discussed, e.g. the "Postgres 19 is late" headline and the second Futamura projection, `compiler = mix(mix, interpreter)`.
3. **Check**: the quotes and specific claims were checked against the transcript, and all of them appear there. The model also left out an ad that was spliced into the video.

An earlier version of this example used the [Microsoft FreeHand](https://github.com/microsoft/FreeHand) agent harness (`freehand -p "<task>"`) with the same model. It also worked well (about 6 min, with a longer free-form write-up), but `summarize.py` calls the model directly so that it gets structured output it can pair with screenshots.

**Key points from the talk** (as summarized, with timestamps)

- **[00:55] Hyper-personalized software.** Meijer's 2023 startup pitch was personalized software built with *partial evaluation* and *Futamura projections*, backed by verifiably safe compute. Investors laughed, so he started giving the ideas away instead.
- **[05:02] The second industrial revolution.** Pre-industrial goods were custom but expensive, and industrial goods are cheap but generic. AI and robotics make things custom *and* cheap.
- **[07:47] Rewrite everything.** "AI writes better code than 99.99% of the people that I've ever worked with." Keep the features and drop the bugs.
- **[09:00] Throw away what you don't use.** A company that uses a few Postgres tables doesn't need a general SQL engine. Generate a bespoke app and drop the other ~90% of the code: "The safest code is the code that you never run."
- **[10:09] "Open source is useless."** It existed because code was expensive to write. Now code can be regenerated, so "good artists copy, great artists steal" is literal.
- **[11:33] "Tokens scale, but humans don't."** Humans have no Moore's Law, and processes like Agile don't change that.
- **[11:50] Most production code is mathematically trivial.** Complexity limits make the set of practical functions small, so "given enough compute, all software is solved."
- **[15:44] Intellectual property is cracking.** Patents need human inventors and copyright needs human authors, so AI-written code can't be protected and is effectively free. "If your business requires lawyers to win, you've already lost."
- **[19:18] Partial evaluation and Futamura projections.** Specializing an interpreter to a program gives a compiled program. Specializing the partial evaluator to an interpreter gives a compiler. Specializing the partial evaluator to itself gives a compiler generator. This is already in production in GraalVM/Truffle.
- **[28:09] An LLM is both an interpreter and a partial evaluator.** The system prompt is the static program and the question is the dynamic input. Models can specialize other models, which he backs with MIT's "Sparks of Weight Space Programming". He calls the third projection "a mathematically sound way to get recursive self-improvement".
- **[31:56] Prediction.** By January 2027 a startup will announce recursive self-improvement built on partial evaluation and Futamura projections.
- **[32:21] Conclusion.** "Software is free." You can no longer make money *from* software, but you can make money *with* it, which he sees as a bigger opportunity than ever.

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
