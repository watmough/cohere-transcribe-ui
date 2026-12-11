"""Summarize-anything web service: send a video, a web page or selected text from any browser (via a
bookmarklet) and get back a summary as Markdown, JSON and PDF.

    .venv/bin/python service.py            # then open http://127.0.0.1:8537/

What it does with a submission:
- a URL yt-dlp recognises as media (YouTube, Vimeo, podcasts, direct .mp4/.mp3 ...), or the page of a
  video that was playing: download (<= 720p), transcribe with Cohere Transcribe 2, summarize with an
  OpenAI-compatible LLM, and take key-moment screenshots;
- any other page: extract the article text with trafilatura and summarize it;
- selected text: summarize the selection.

Configuration is by environment variable only (see deploy/media-summarizer.env.example); nothing
host-specific or secret lives in the code. Jobs run one at a time on a single worker thread.
"""

import base64
import copy
import hashlib
import hmac
import html
import json
import os
import pathlib
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
import urllib.parse
import uuid

import uvicorn
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from starlette.routing import Route

import summarize

HERE = pathlib.Path(__file__).parent


# --------------------------------------------------------------------------- configuration

def env(name, default=None):
    v = os.environ.get(name)
    return v if v not in (None, "") else default


HOST = env("SUMMARIZER_HOST", "127.0.0.1")
PORT = int(env("SUMMARIZER_PORT", "8537"))
DATA = pathlib.Path(env("SUMMARIZER_DATA", "~/.local/share/media-summarizer")).expanduser()
TOKEN = env("SUMMARIZER_TOKEN")                      # optional shared secret for the web UI and API
PUBLIC_URL = env("SUMMARIZER_PUBLIC_URL")            # base URL baked into bookmarklets (default: as browsed)
API_BASE = env("SUMMARY_API_BASE", "http://localhost:11434/v1")
LLM_MODEL = env("SUMMARY_MODEL", "qwen3.8:27b")
API_KEY = env("SUMMARY_API_KEY")
EFFORT = env("SUMMARY_EFFORT", "medium")
ASR_MODEL = env("SUMMARIZER_ASR_MODEL", "full")     # "nano" or "full"
MAX_MINUTES = float(env("SUMMARIZER_MAX_MINUTES", "180"))
KEEP_DAYS = float(env("SUMMARIZER_KEEP_DAYS", "30"))
KEEP_MEDIA = env("SUMMARIZER_KEEP_MEDIA", "0") == "1"
YTDLP_COOKIES = env("SUMMARIZER_YTDLP_COOKIES")      # optional cookies.txt for sites that need sign-in
YTDLP_JS = env("SUMMARIZER_YTDLP_JS_RUNTIME")        # deno/node/bun for YouTube; default: first found
MAX_UPLOAD = float(env("SUMMARIZER_MAX_UPLOAD_MB", "4096")) * 1024 * 1024   # largest file upload
MAX_TEXT = 150_000                                   # characters of page/selection text sent to the model
JOBS = DATA / "jobs"
JOB_ID = re.compile(r"^[0-9a-f]{12}$")
AUTH_COOKIE = "ms_auth"


# --------------------------------------------------------------------------- jobs

class Store:
    """Jobs live in DATA/jobs/<id>/job.json; this keeps them in memory too."""

    def __init__(self):
        self.lock = threading.RLock()
        self.jobs: dict[str, dict] = {}
        self.queue: "queue.Queue[str]" = queue.Queue()

    def load(self):
        JOBS.mkdir(parents=True, exist_ok=True)
        for f in sorted(JOBS.glob("*/job.json")):
            try:
                job = json.loads(f.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            if job["status"] == "uploading":              # upload cut off by a restart: discard
                shutil.rmtree(f.parent, ignore_errors=True)
                continue
            if job["status"] in ("queued", "running"):   # interrupted by a restart: run again
                job.update(status="queued", stage="Queued (restarted)", progress=0)
                self.queue.put(job["id"])
            self.jobs[job["id"]] = job

    def dir(self, job_id: str) -> pathlib.Path:
        return JOBS / job_id

    def create(self, inp: dict, enqueue: bool = True) -> dict:
        job_id = uuid.uuid4().hex[:12]
        job = {"id": job_id, "created": time.time(), "status": "queued" if enqueue else "uploading",
               "stage": "Queued" if enqueue else "Uploading", "progress": 0,
               "title": inp.get("title") or inp.get("url") or inp.get("upload_name") or "Selected text",
               "input": inp, "files": [], "log": [], "error": None, "detail": None, "elapsed": None}
        self.dir(job_id).mkdir(parents=True)
        self.save(job)
        if enqueue:
            self.queue.put(job_id)
        return job

    def requeue(self, job: dict, **kw):
        """Run a failed (or just-uploaded) job again."""
        with self.lock:
            live = self.jobs[job["id"]]
            self.update(live, status="queued", stage="Queued", progress=0, error=None, error_kind=None,
                        error_detail=None, **kw)
        self.queue.put(job["id"])

    def save(self, job: dict):
        with self.lock:
            self.jobs[job["id"]] = job
            tmp = self.dir(job["id"]) / "job.json.tmp"
            tmp.write_text(json.dumps(job, ensure_ascii=False, indent=1))
            tmp.replace(self.dir(job["id"]) / "job.json")

    def update(self, job: dict, **kw):
        with self.lock:
            job.update(kw)
            if "stage" in kw:
                job["log"] = job["log"] + [f"{time.strftime('%H:%M:%S')} {kw['stage']}"]
            self.save(job)

    def get(self, job_id: str):
        """A snapshot copy, safe to serialise while the worker updates the job."""
        with self.lock:
            job = self.jobs.get(job_id)
            return copy.deepcopy(job) if job else None

    def recent(self, n: int = 50) -> list[dict]:
        with self.lock:
            return sorted(self.jobs.values(), key=lambda j: j["created"], reverse=True)[:n]

    def delete(self, job_id: str):
        with self.lock:
            self.jobs.pop(job_id, None)
        shutil.rmtree(self.dir(job_id), ignore_errors=True)

    def expire(self):
        cutoff = time.time() - KEEP_DAYS * 86400
        for job in self.recent(10_000):
            if job["created"] < cutoff and job["status"] in ("done", "failed"):
                self.delete(job["id"])


store = Store()


class JobError(Exception):
    """A failure with a message fit to show the user.

    kind lets the job page offer the right way forward (e.g. "blocked" -> upload the file instead);
    detail keeps the underlying tool's message for a "Technical details" section."""

    def __init__(self, message: str, kind: str = None, detail: str = None):
        super().__init__(message)
        self.kind, self.detail = kind, detail


def site_name(url: str) -> str:
    host = urllib.parse.urlparse(url or "").hostname or ""
    return re.sub(r"^(www|m|music)\.", "", host) or "the site"


def media_error(e: Exception, url: str) -> JobError:
    """Turn a yt-dlp error into a plain explanation, classified by what the user can do about it."""
    raw = strip_ansi(str(e))
    low = raw.lower()
    site = site_name(url)
    if re.search(r"not a bot|http error 429|too many requests|http error 403|forbidden", low):
        return JobError(f"{site} wouldn't let this server download the video: it asked the server to sign in "
                        "to prove it isn't a bot. Sites do this when they see a lot of downloads from one "
                        "network, and it usually clears up within a few hours to a day.", "blocked", raw)
    if re.search(r"confirm your age|age.restricted|inappropriate for some users", low):
        return JobError(f"This video on {site} is age-restricted, so only a signed-in viewer can get it.",
                        "signin", raw)
    if re.search(r"private video|members.only|join this channel|requires? (authentication|login|sign.?in)"
                 r"|log ?in|sign ?in", low):
        return JobError(f"This video on {site} needs you to be signed in (it may be private or "
                        "members-only), so the server can't get it.", "signin", raw)
    if re.search(r"not available in your country|geo.?restrict|not available in your region", low):
        return JobError(f"{site} doesn't make this video available in the server's country.", "geo", raw)
    if "unsupported url" in low:
        return JobError(f"The server doesn't know how to download video from {site}.", "unsupported", raw)
    return JobError(f"The server couldn't download the video from {site}.", "download", raw)


# --------------------------------------------------------------------------- processing

MEDIA_EXT = re.compile(r"\.(mp4|m4v|mov|mkv|webm|mp3|m4a|aac|wav|flac|ogg|opus)(\?|$)", re.I)
_extractors = None


def is_media_url(url: str) -> bool:
    """True if a specific yt-dlp extractor (not the generic one) handles this URL, or it is a media file."""
    global _extractors
    if MEDIA_EXT.search(urllib.parse.urlparse(url).path):
        return True
    if _extractors is None:
        from yt_dlp.extractor import gen_extractor_classes
        _extractors = [ie for ie in gen_extractor_classes() if ie.ie_key() != "Generic"]
    return any(ie.suitable(url) for ie in _extractors)


def ydl_opts(**extra) -> dict:
    opts = {"quiet": True, "no_warnings": True, "noplaylist": True, "noprogress": True}
    if YTDLP_COOKIES:
        opts["cookiefile"] = YTDLP_COOKIES
    runtime = YTDLP_JS or next((r for r in ("deno", "node", "bun") if shutil.which(r)), None)
    if runtime:
        opts["js_runtimes"] = {runtime: {}}
    opts.update(extra)
    return opts


def run_media(job: dict, url: str):
    import yt_dlp
    d = store.dir(job["id"])
    store.update(job, stage="Looking up media", progress=0.02)
    try:
        with yt_dlp.YoutubeDL(ydl_opts()) as ydl:
            info = ydl.extract_info(url, download=False)
    except yt_dlp.utils.DownloadError as e:
        raise media_error(e, url)
    if info.get("_type") == "playlist":
        raise JobError("That URL is a playlist; submit a single video.")
    if info.get("is_live"):
        raise JobError("Live streams can't be summarized until they have finished.")
    if (info.get("duration") or 0) > MAX_MINUTES * 60:
        raise JobError(f"Too long: {info['duration'] / 60:.0f} min (limit {MAX_MINUTES:.0f} min).")
    title = info.get("title") or job["title"]
    store.update(job, title=title, stage="Downloading", progress=0.05)

    def hook(p):
        total = p.get("total_bytes") or p.get("total_bytes_estimate")
        if p.get("status") == "downloading" and total:
            job["progress"] = 0.05 + 0.15 * min(1.0, p.get("downloaded_bytes", 0) / total)

    opts = ydl_opts(format="bv*[height<=720]+ba/b[height<=720]/bv*+ba/b", merge_output_format="mp4/mkv",
                    outtmpl=str(d / "media.%(ext)s"), progress_hooks=[hook])
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.process_ie_result(info, download=True)
    except yt_dlp.utils.DownloadError as e:
        raise media_error(e, url)
    media = next((p for p in d.glob("media.*") if p.suffix not in (".part", ".ytdl")), None)
    if media is None:
        raise JobError("Download produced no file.")
    meta = {k: info.get(k) for k in ("id", "title", "uploader", "upload_date", "duration", "webpage_url")}
    if not job["input"].get("context"):
        # The title, channel and description spell names and jargon correctly, which the speech
        # recognizer often doesn't; give them to the model as context.
        desc = re.sub(r"\s+", " ", info.get("description") or "")[:800]
        job["input"]["auto_context"] = " ".join(x for x in (
            f"Title: {info.get('title')}." if info.get("title") else "",
            f"Channel: {info.get('uploader')}." if info.get("uploader") else "",
            f"Description: {desc}" if desc else "") if x)
    try:
        transcribe_and_summarize(job, media, url, meta)
    finally:
        if not KEEP_MEDIA:
            media.unlink(missing_ok=True)


def transcribe_and_summarize(job: dict, media: pathlib.Path, source: str, meta: dict):
    import transcribe
    from server import MODELS, SAMPLE_RATE, state
    d = store.dir(job["id"])
    store.update(job, stage="Decoding audio", progress=0.2)
    try:
        audio = transcribe.decode_file(media)
    except SystemExit as e:                      # decode_file is CLI-oriented
        raise JobError("The server couldn't read any audio from that file. Is it a video or audio "
                       "recording?", "decode", str(e))
    duration = len(audio) / SAMPLE_RATE
    if duration < 1:
        raise JobError("No audio found.")
    if duration > MAX_MINUTES * 60:
        raise JobError(f"Too long: {duration / 60:.0f} min (limit {MAX_MINUTES:.0f} min).")

    store.update(job, stage=f"Loading speech model ({ASR_MODEL})", progress=0.22)
    transcribe.ensure_model(ASR_MODEL)
    store.update(job, stage=f"Transcribing {fmt(duration)} of audio", progress=0.25)

    def progress(i, n, done, rate):
        job["progress"] = 0.25 + 0.35 * done / duration
        job["detail"] = f"{fmt(done)} / {fmt(duration)} ({rate:.0f}x realtime)"

    segments, words, elapsed = transcribe.transcribe_audio(audio, ASR_MODEL, None, "clean", 120.0, progress)
    del audio
    result = {"source": source, **meta, "model": MODELS[ASR_MODEL]["id"], "language": None, "mode": "clean",
              "device": state["device"], "duration": round(duration, 3), "elapsed": round(elapsed, 2),
              "segments": segments, "words": words}
    transcribe.write_outputs(result, d, "transcript")
    job["detail"] = None

    lines = summarize.timestamped(result)
    context = job["input"].get("context") or job["input"].get("auto_context")
    summary = ask(job, summarize.transcript_prompt(lines, context, job["input"].get("glossary")), 0.6)
    images = {}
    if has_video(media):
        store.update(job, stage="Taking screenshots", progress=0.92)
        images = summarize.screenshots(media, summary, duration, 1024, "images", d)
    write_reports(job, summary, result, images, lines, "Transcript", "Full timestamped transcript",
                  ["transcript.json", "transcript.srt", "transcript.txt"])


def run_upload(job: dict):
    d = store.dir(job["id"])
    inp = job["input"]
    media = d / inp["upload"]
    if not media.is_file():
        raise JobError("The uploaded file is no longer on the server. Please upload it again.", "upload_missing")
    if not inp.get("context") and inp.get("title"):
        inp["auto_context"] = f"Title: {inp['title']}."
    meta = {"title": inp.get("title") or inp.get("upload_name")}
    if inp.get("url"):
        meta["webpage_url"] = inp["url"]
    transcribe_and_summarize(job, media, inp.get("url") or inp.get("upload_name") or "upload", meta)
    if not KEEP_MEDIA:                  # kept after a failure, so "Try again" doesn't need a re-upload
        media.unlink(missing_ok=True)


def run_page(job: dict, url: str):
    import trafilatura
    store.update(job, stage="Fetching page", progress=0.05)
    page = trafilatura.fetch_url(url)
    if not page:
        raise JobError("Couldn't fetch that page (it may need sign-in). "
                       "Select the text you want summarized and use the bookmarklet again.")
    text = trafilatura.extract(page, url=url, include_tables=True, include_comments=False)
    md = trafilatura.extract_metadata(page)
    if not text or len(text) < 200:
        raise JobError("Couldn't find enough article text on that page. "
                       "Select the text you want summarized and use the bookmarklet again.")
    title = (md.title if md and md.title else None) or job["title"]
    store.update(job, title=title)
    run_text(job, text, "web page", url, title)


def run_text(job: dict, text: str, what: str, source: str, title: str):
    d = store.dir(job["id"])
    truncated = len(text) > MAX_TEXT
    text = text[:MAX_TEXT]
    (d / "source.txt").write_text(text)
    summary = ask(job, summarize.document_prompt(text, what, job["input"].get("context"),
                                                job["input"].get("glossary")), 0.1)
    if truncated:
        summary.setdefault("open_questions", []).append(
            f"Only the first {MAX_TEXT:,} characters of the text were summarized.")
    write_reports(job, summary, {"source": source, "title": title}, {}, text, "Source text",
                  "Full text", ["source.txt"])


def ask(job: dict, prompt: str, progress: float) -> dict:
    store.update(job, stage=f"Summarizing with {LLM_MODEL} (~{len(prompt) // 4:,} tokens in)", progress=progress)
    try:
        return summarize.ask_model(prompt, API_BASE, LLM_MODEL, EFFORT, API_KEY)
    except OSError as e:
        raise JobError(f"The summary model at {API_BASE} isn't reachable: {e}")
    except ValueError as e:
        raise JobError(f"The model's reply couldn't be used: {str(e)[:300]}")


def write_reports(job, summary, source_meta, images, full_text, heading, label, extra_files):
    """summary.json, summary.md (self-contained), report.html (web view) and summary.pdf."""
    d = store.dir(job["id"])
    store.update(job, stage="Writing report", progress=0.95)
    summary["_source"] = {k: v for k, v in source_meta.items() if k not in ("segments", "words")}
    summary["_submitted"] = {k: v for k, v in job["input"].items() if k != "selection"}
    (d / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))

    # Self-contained Markdown: images inlined as base64
    inline = {i: "data:image/jpeg;base64," + base64.b64encode((d / src).read_bytes()).decode()
              for i, src in images.items()}
    (d / "summary.md").write_text(summarize.render(summary, source_meta, inline, True, full_text, heading, label))

    # HTML for the browser and the PDF: Markdown rendered with raw HTML disabled, images as files
    body = md_to_html(summarize.render(summary, source_meta, images, False, ""))
    text_html = f"<h2>{html.escape(heading)}</h2><div class='fulltext'>{html.escape(full_text)}</div>"
    (d / "report.html").write_text(report_page(summary.get("title") or job["title"],
                                               body + f"<details><summary>{html.escape(label)}</summary>"
                                               + text_html + "</details>"))
    files = ["summary.md", "summary.json"]
    try:
        from weasyprint import HTML
        HTML(string=report_page(summary.get("title") or job["title"], body + text_html, pdf=True),
             base_url=str(d) + "/").write_pdf(d / "summary.pdf")
        files.append("summary.pdf")
    except Exception as e:     # PDF is a nice-to-have: report it but keep the rest
        store.update(job, stage=f"PDF not generated: {e}")
    store.update(job, title=summary.get("title") or job["title"],
                 files=files + extra_files + ["report.html"])


def process(job: dict):
    inp = job["input"]
    started = time.time()
    store.update(job, status="running", stage="Starting", progress=0.01, error=None, error_kind=None,
                 error_detail=None)
    try:
        if inp.get("upload"):
            run_upload(job)
        elif inp.get("selection"):
            run_text(job, inp["selection"], "piece of text selected from a web page"
                     + (f" titled {inp['title']!r}" if inp.get("title") else ""),
                     inp.get("url") or "selection", inp.get("title") or "Selected text")
        elif inp.get("mode") == "video" or is_media_url(inp["url"]):
            try:
                run_media(job, inp["url"])
            except JobError as first:
                if not inp.get("src") or first.kind not in ("unsupported", "download"):
                    raise
                try:
                    run_media(job, inp["src"])      # the page itself isn't supported; try the <video> source
                except JobError:
                    raise first from None
        else:
            run_page(job, inp["url"])
        store.update(job, status="done", stage="Done", progress=1.0, elapsed=round(time.time() - started))
    except JobError as e:
        store.update(job, status="failed", stage="Failed", error=str(e), error_kind=e.kind, error_detail=e.detail)
    except Exception as e:
        traceback.print_exc()
        store.update(job, status="failed", stage="Failed", error=f"Unexpected error: {e}")


def worker():
    while True:
        job_id = store.queue.get()
        with store.lock:
            job = store.jobs.get(job_id)      # the live object: the worker owns it while running
        if job and job["status"] == "queued":
            process(job)


def janitor():
    while True:
        store.expire()
        time.sleep(3600)


# --------------------------------------------------------------------------- helpers

def strip_ansi(s: str) -> str:
    return re.sub(r"\x1b\[[0-9;]*m", "", s).replace("ERROR: ", "")


def fmt(t: float) -> str:
    return summarize.fmt_time(t)


def has_video(path: pathlib.Path) -> bool:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries",
                          "stream=codec_type", "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    return "video" in out.stdout


def md_to_html(text: str) -> str:
    from markdown_it import MarkdownIt
    return MarkdownIt("commonmark", {"html": False}).enable("table").render(text)


CSS = """
:root { --fg:#1d1d1f; --muted:#6e6e73; --bg:#fff; --card:#f5f5f7; --line:#d2d2d7; --accent:#0a66c2;
        --ok:#1a7f37; --bad:#c0362c; }
@media (prefers-color-scheme: dark) { :root { --fg:#f5f5f7; --muted:#a1a1a6; --bg:#161618; --card:#232326;
        --line:#3a3a3d; --accent:#4c9aff; --ok:#3fb950; --bad:#ff6b5e; } }
* { box-sizing: border-box; }
body { font: 16px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; color: var(--fg);
       background: var(--bg); margin: 0 auto; max-width: 860px; padding: 24px 16px 64px; }
a { color: var(--accent); }
h1 { font-size: 1.6rem; line-height: 1.25; margin: 0 0 12px; }
h2 { font-size: 1.2rem; margin: 28px 0 8px; } h3 { font-size: 1.05rem; margin: 20px 0 6px; }
img { max-width: 100%; height: auto; border-radius: 6px; border: 1px solid var(--line); }
blockquote { margin: 8px 0; padding: 2px 12px; border-left: 3px solid var(--line); color: var(--muted); }
code { font-size: .9em; background: var(--card); padding: 1px 4px; border-radius: 4px; overflow-wrap: anywhere; }
.card { background: var(--card); border-radius: 10px; padding: 16px; margin: 16px 0; }
.muted { color: var(--muted); } .ok { color: var(--ok); } .bad { color: var(--bad); }
.btn { display: inline-block; padding: 8px 14px; border-radius: 8px; background: var(--accent); color: #fff;
       text-decoration: none; border: 0; font: inherit; cursor: pointer; margin: 4px 6px 4px 0; }
.btn.secondary { background: transparent; color: var(--accent); border: 1px solid var(--line); }
input, textarea { width: 100%; font: inherit; color: var(--fg); background: var(--bg);
                  border: 1px solid var(--line); border-radius: 8px; padding: 8px; }
textarea { min-height: 90px; } label { display: block; margin: 10px 0 4px; font-weight: 600; }
table { border-collapse: collapse; width: 100%; } td, th { padding: 6px 8px; border-bottom: 1px solid var(--line);
        text-align: left; vertical-align: top; }
progress { width: 100%; height: 10px; }
.fulltext { white-space: pre-wrap; font-size: .92em; }
.bm { display: inline-block; padding: 8px 14px; border: 2px dashed var(--accent); border-radius: 8px;
      font-weight: 700; text-decoration: none; }
pre { white-space: pre-wrap; word-break: break-all; background: var(--card); padding: 10px; border-radius: 8px;
      font-size: .8em; }
label.drop { display: block; border: 2px dashed var(--line); border-radius: 10px; padding: 26px 16px;
             text-align: center; cursor: pointer; font-weight: normal; background: var(--bg); margin: 10px 0; }
label.drop:hover, label.drop.over { border-color: var(--accent); }
.card .card { background: var(--bg); }
ol.steps { padding-left: 22px; } ol.steps > li { margin: 0 0 14px; }
.cmd { display: flex; gap: 6px; align-items: flex-start; } .cmd pre { flex: 1; margin: 4px 0; }
.cmd .btn { margin: 4px 0; padding: 6px 10px; }
"""
PDF_CSS = """
@page { size: A4; margin: 18mm 16mm; @bottom-right { content: counter(page) " / " counter(pages);
        font-size: 9pt; color: #888; } }
body { font: 10.5pt/1.45 "DejaVu Sans", "Helvetica Neue", Arial, sans-serif; color: #111; }
h1 { font-size: 18pt; } h2 { font-size: 13pt; margin-top: 16pt; } h3 { font-size: 11pt; }
img { max-width: 100%; border: 1px solid #ccc; } blockquote { color: #444; border-left: 2pt solid #ccc;
      margin-left: 0; padding-left: 8pt; } .fulltext { white-space: pre-wrap; font-size: 9pt; }
code { word-break: break-all; }
"""


def report_page(title: str, body: str, pdf: bool = False) -> str:
    return (f"<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' "
            f"content='width=device-width, initial-scale=1'><title>{html.escape(title)}</title>"
            f"<style>{PDF_CSS if pdf else CSS}</style></head><body>{body}</body></html>")


def page(title: str, body: str, status: int = 200) -> HTMLResponse:
    return HTMLResponse(report_page(title, body), status_code=status)


def base_url(request: Request) -> str:
    return (PUBLIC_URL or str(request.base_url)).rstrip("/")


# --------------------------------------------------------------------------- auth

def auth_value() -> str:
    return hashlib.sha256(f"media-summarizer:{TOKEN}".encode()).hexdigest()


def authorized(request: Request) -> bool:
    if not TOKEN:
        return True
    bearer = request.headers.get("authorization", "")
    if bearer.startswith("Bearer ") and hmac.compare_digest(bearer[7:], TOKEN):
        return True
    return hmac.compare_digest(request.cookies.get(AUTH_COOKIE, ""), auth_value())


def set_auth_cookie(resp: Response, request: Request):
    resp.set_cookie(AUTH_COOKIE, auth_value(), max_age=400 * 86400, httponly=True, samesite="lax",
                    secure=request.url.scheme == "https")


class Guard(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        path = request.url.path
        if path in ("/login", "/healthz", "/favicon.ico") or authorized(request):
            resp = await call_next(request)
        elif TOKEN and hmac.compare_digest(request.query_params.get("token", ""), TOKEN):
            # ?token=... once per browser: remember it in a cookie and drop it from the address bar
            q = urllib.parse.urlencode([(k, v) for k, v in request.query_params.multi_items() if k != "token"])
            resp = RedirectResponse(path + (f"?{q}" if q else ""), status_code=303)
            set_auth_cookie(resp, request)
        elif path.startswith("/api/"):
            resp = JSONResponse({"error": "unauthorized"}, status_code=401)
        else:
            resp = RedirectResponse("/login?next=" + urllib.parse.quote(path + (
                f"?{request.url.query}" if request.url.query else "")), status_code=303)
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("Referrer-Policy", "no-referrer")
        resp.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        return resp


async def login(request: Request):
    nxt = request.query_params.get("next") or "/"
    if request.method == "POST":
        form = await request.form()
        nxt = str(form.get("next") or "/")
        if not nxt.startswith("/") or nxt.startswith("//"):
            nxt = "/"
        if TOKEN and hmac.compare_digest(str(form.get("token", "")), TOKEN):
            resp = RedirectResponse(nxt, status_code=303)
            set_auth_cookie(resp, request)
            return resp
        return page("Sign in", "<h1>Sign in</h1><p class='bad'>Wrong token.</p>"
                    "<p><a href='javascript:history.back()'>Try again</a></p>", 401)
    return page("Sign in", f"""<h1>Media Summarizer</h1><div class=card><form method=post id=f>
<label for=t>Access token</label><input id=t name=token type=password autofocus autocomplete=current-password>
<input type=hidden name=next id=n value="{html.escape(nxt)}"><p><button class=btn>Sign in</button></p></form>
<p class=muted>The token is the <code>SUMMARIZER_TOKEN</code> set on the server. This browser stays signed in.</p>
</div><script>document.getElementById('f').onsubmit=()=>{{document.getElementById('n').value+=location.hash}}</script>""")


# --------------------------------------------------------------------------- pages and API

def upload_zone(prompt: str = "Drop a video or audio file here, or click to choose one") -> str:
    return (f"<label class=drop id=upzone>📁 <b>{html.escape(prompt)}</b><br><span class=muted>Video gives "
            "you screenshots too; audio only is smaller and quicker to upload.</span>"
            "<input type=file id=upfile accept='video/*,audio/*,.mkv,.mov,.m4a,.opus,.flac' hidden></label>"
            "<progress id=upbar max=1 value=0 style='display:none'></progress><p id=upmsg class=muted></p>")


# Sends the file as the raw request body (no multipart, no temp files) with its details in a header.
# The custom header also means another site can't make the browser send an upload here.
UPLOAD_JS = """
function setupUpload(endpoint, meta) {
  const zone = document.getElementById('upzone'), input = document.getElementById('upfile'),
        bar = document.getElementById('upbar'), msg = document.getElementById('upmsg');
  const fail = text => { msg.className = 'bad'; msg.textContent = text; bar.style.display = 'none'; };
  const send = file => {
    if (!file) return;
    const x = new XMLHttpRequest();
    x.open('POST', endpoint);
    x.setRequestHeader('Content-Type', 'application/octet-stream');
    x.setRequestHeader('X-Summarizer-Upload',
                       encodeURIComponent(JSON.stringify(Object.assign({name: file.name}, meta ? meta() : {}))));
    bar.style.display = ''; bar.value = 0; msg.className = 'muted';
    msg.textContent = 'Uploading ' + file.name + '…';
    x.upload.onprogress = e => {
      if (!e.lengthComputable) return;
      bar.value = e.loaded / e.total;
      msg.textContent = 'Uploading ' + file.name + ': ' + Math.round(100 * e.loaded / e.total) + '% of ' +
                        (e.total / 1048576).toFixed(e.total < 10485760 ? 1 : 0) + ' MB';
    };
    x.onload = () => {
      let j = {}; try { j = JSON.parse(x.responseText); } catch (e) {}
      if (x.status >= 200 && x.status < 300) { msg.textContent = 'Uploaded. Starting…'; location.href = '/jobs/' + j.id; }
      else fail(j.error || ('Upload failed (error ' + x.status + ')'));
    };
    x.onerror = () => fail('Upload failed: the connection to the server dropped.');
    x.send(file);
  };
  input.onchange = () => send(input.files[0]);
  zone.ondragover = e => { e.preventDefault(); zone.classList.add('over'); };
  zone.ondragleave = () => zone.classList.remove('over');
  zone.ondrop = e => { e.preventDefault(); zone.classList.remove('over'); send(e.dataTransfer.files[0]); };
}
"""


def copy_cmd(cmd: str) -> str:
    return (f"<div class=cmd><pre>{html.escape(cmd)}</pre><button class='btn secondary' type=button "
            "onclick=\"navigator.clipboard.writeText(this.previousElementSibling.textContent);"
            "this.textContent='Copied'\">Copy</button></div>")


FALLBACK_KINDS = ("blocked", "signin", "geo", "unsupported", "download", "decode", "upload_missing")


def fallback_panel(job: dict) -> str:
    """Step-by-step help for getting the recording to the server another way."""
    url = job["input"].get("url") or ""
    site = site_name(url)
    youtube = site in ("youtube.com", "youtu.be", "youtube-nocookie.com")
    q = '"' + url.replace('"', "%22") + '"'
    if not url:        # an upload that failed: just offer another upload
        return (f"<div class=card id=fallback style='display:none'><h2>Try another file</h2>{upload_zone()}"
                "</div>")
    own = ("<li>If it's <b>your own video</b>: in YouTube Studio open <i>Content</i>, then the video's ⋮ menu → "
           "<i>Download</i>.</li>" if youtube else
           "<li>Look for a <b>Download</b> button near the video or in its ⋯ / share menu: many sites "
           "(podcasts, Vimeo, conference sites) have one.</li>")
    terms = ("<p class=muted>Downloading from YouTube is against YouTube's terms unless YouTube itself offers "
             "the download; it's your call.</p>" if youtube else
             "<p class=muted>Check the site's terms: some don't allow downloading without their own download "
             "button.</p>")
    return f"""<div class=card id=fallback style="display:none">
<h2>You can still summarize it: upload the file instead</h2>
<p>Only the server was turned away. Your own browser and computer can still get the video, and once you
upload it here, this summary carries on with the same title and link.</p>
<ol class=steps>
<li><b>Get a copy of the video</b> (<a href="{html.escape(url)}" target=_blank rel=noreferrer>open it on
{html.escape(site)}</a>):
<ul>{own}
<li>Or use <a href="https://github.com/yt-dlp/yt-dlp#installation" target=_blank rel=noreferrer>yt-dlp</a>
on your own computer (<code>brew install yt-dlp</code>, <code>winget install yt-dlp</code> or
<code>pip install yt-dlp</code>), then run:
{copy_cmd(f'yt-dlp -f "b[height<=720]/bv*[height<=720]+ba/b" {q}')}
For audio only (smaller, quicker to upload, no screenshots):
{copy_cmd(f'yt-dlp -x --audio-format m4a {q}')}
If it also says to <i>sign in</i> or <i>confirm you're not a bot</i>, add
<code>--cookies-from-browser chrome</code> (or <code>firefox</code>, <code>edge</code>, <code>safari</code>) so
it uses the sign-in from your browser.</li></ul>{terms}</li>
<li><b>Upload it here:</b>{upload_zone()}</li>
</ol>
<p class=muted>Or wait and <button class="btn secondary" type=button id=retry>Try the server download again</button>
{"Blocks like this usually clear within a day." if job.get("error_kind") == "blocked" else ""}</p>
</div>"""

STATUS_ICON = {"uploading": "⬆️", "queued": "⏳", "running": "⚙️", "done": "✅", "failed": "❌"}


async def home(request: Request):
    rows = "".join(
        f"<tr><td>{STATUS_ICON.get(j['status'], '')}</td><td><a href='/jobs/{j['id']}'>"
        f"{html.escape(str(j['title'])[:120])}</a></td><td class=muted>"
        f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(j['created']))}</td></tr>"
        for j in store.recent(30)) or "<tr><td colspan=3 class=muted>No summaries yet.</td></tr>"
    return page("Media Summarizer", f"""<h1>Media Summarizer</h1>
<p class=muted>Summarize a video, a web page or some text. Install the
<a href="/bookmarklet">bookmarklet</a> to send whatever you're watching or reading in one click.</p>
<div class=card><form id=f>
<label for=u>URL (video, podcast or web page)</label><input id=u type=url placeholder="https://...">
<label for=s>…or paste text</label><textarea id=s></textarea>
<label>…or upload a recording</label>{upload_zone()}
<details><summary class=muted>Options</summary>
<label for=c>Context (what is this?)</label><input id=c placeholder="e.g. weekly team meeting about the Q3 launch">
<label for=g>Glossary (names and terms to spell correctly)</label><input id=g placeholder="e.g. Kubernetes, Ana Ruiz, SEG-Y">
</details><p><button class=btn>Summarize</button> <span id=err class=bad></span></p></form></div>
<h2>Recent</h2><table>{rows}</table>
<script>
document.getElementById('f').onsubmit = async e => {{
  e.preventDefault();
  const v = id => document.getElementById(id).value.trim();
  const body = {{url: v('u'), selection: v('s'), context: v('c'), glossary: v('g'), mode: 'page'}};
  const r = await fetch('/api/jobs', {{method: 'POST', headers: {{'Content-Type': 'application/json'}},
                                     body: JSON.stringify(body)}});
  const j = await r.json();
  if (r.ok) location.href = '/jobs/' + j.id; else document.getElementById('err').textContent = j.error;
}};
{UPLOAD_JS}
setupUpload('/api/upload', () => {{
  const v = id => document.getElementById(id).value.trim();
  return {{url: v('u'), context: v('c'), glossary: v('g')}};
}});
</script>""")


def bookmarklet_js(origin: str) -> str:
    js = """(()=>{const O=%s;const s=String(getSelection()||'').trim().slice(0,100000);
const m=[...document.querySelectorAll('video,audio')];const v=m.find(e=>!e.paused)||m.find(e=>e.currentTime>0);
const h=/^https?:/.test(location.href);const d={t:document.title};if(h)d.u=location.href;if(s)d.s=s;
if(v){d.m='video';d.at=Math.floor(v.currentTime);const c=v.currentSrc||v.src||'';if(/^https?:/.test(c))d.src=c}
else d.m='page';
if(!h){if(d.src)d.u=d.src;else if(!s)d.m='upload'}
const w=window.open(O+'/submit#'+encodeURIComponent(JSON.stringify(d)),'_blank');
if(!w)alert('Allow pop-ups for this site to use Summarize.')})()""" % json.dumps(origin)
    return "javascript:" + urllib.parse.quote(re.sub(r"\n", "", js), safe="(){}[]=>,;:'!.|&+/*?-_~")


async def bookmarklet(request: Request):
    origin = base_url(request)
    js = bookmarklet_js(origin)
    return page("Bookmarklet", f"""<h1>Install the bookmarklet</h1>
<p>Drag this button to your bookmarks bar:</p>
<p><a class=bm href="{html.escape(js)}" onclick="alert('Drag me to your bookmarks bar instead of clicking.');return false">📝 Summarize</a></p>
<p class=muted>It sends this server, <code>{html.escape(origin)}</code>: the <b>selected text</b> if you've
selected some, otherwise the <b>video or audio that's playing</b> (with its page URL and position),
otherwise the <b>page URL</b>. A new tab shows progress and then links to the Markdown, JSON and PDF.
On a page with no web address the server can open (a local file, for example) it opens an upload page
instead.</p>
<h2>Browser notes</h2>
<div class=card>
<p><b>Chrome, Edge, Brave:</b> show the bookmarks bar (Ctrl/⌘+Shift+B), then drag the button onto it.</p>
<p><b>Firefox:</b> show the bookmarks toolbar (Ctrl/⌘+Shift+B), then drag the button onto it.</p>
<p><b>Safari (macOS):</b> show the Favorites bar (⌘+Shift+B) and drag the button onto it. If Safari won't
accept the drag: bookmark any page (⌘D) into Favorites, then right-click it → <i>Edit Address</i> and paste
the code below.</p>
<p><b>Safari / Chrome on iPhone or iPad:</b> bookmark any page, edit the bookmark, and replace its address
with the code below.</p>
<p><b>Pop-ups:</b> the bookmarklet opens a new tab; if the browser blocks it, allow pop-ups for that site.</p>
</div>
<label>Bookmarklet code <button class="btn secondary" onclick="navigator.clipboard.writeText(document.getElementById('code').textContent);this.textContent='Copied'">Copy</button></label>
<pre id=code>{html.escape(js)}</pre>
<p class=muted>Bookmarklets don't run on the browser's own pages (new tab, settings, the PDF viewer in some
browsers). Limits: videos inside cross-site embeds (e.g. a YouTube player embedded in a blog) aren't
visible to the bookmarklet; open the video on its own page. Pages behind a sign-in can't be fetched by the
server; select the text and use the bookmarklet on the selection instead.</p>
<p><a href="/">← Home</a></p>""")


async def submit(request: Request):
    """Landing page for the bookmarklet: reads the URL fragment and creates the job. With nothing usable
    to send (a local file, a page the server can't take) it becomes an upload page."""
    return page("Summarize", f"""<div id=sending><h1>Submitting…</h1><p class=muted>Sending to the summarizer.</p></div>
<div id=upload style="display:none"><h1>Upload a recording</h1>
<p id=why></p><p id=hint class=muted></p>{upload_zone()}
<p class=muted>Or <a href="/">paste a link or some text</a> instead.</p></div>
<script>
{UPLOAD_JS}
let d = {{}};
const showUpload = why => {{
  document.getElementById('sending').style.display = 'none';
  document.getElementById('upload').style.display = '';
  const w = document.getElementById('why');
  if (why) {{ w.textContent = why; w.className = d.error ? 'bad' : ''; }}
  if (d.t) document.getElementById('hint').textContent = 'From: ' + d.t;
  setupUpload('/api/upload', () => ({{title: d.t || ''}}));
}};
(async () => {{
  try {{ d = JSON.parse(decodeURIComponent(location.hash.slice(1))); }} catch (e) {{}}
  history.replaceState(null, '', '/submit');
  if (d.m === 'upload' || (!d.u && !d.s))
    return showUpload(d.m === 'upload' ? "This page doesn't have a web address the server can open (it may be " +
                      "a file on your computer). Choose the file and it'll be uploaded and summarized." : '');
  const body = {{url: d.u, title: d.t, selection: d.s || '', mode: d.m, at: d.at, src: d.src}};
  const r = await fetch('/api/jobs', {{method: 'POST', headers: {{'Content-Type': 'application/json'}},
                                     body: JSON.stringify(body)}});
  const j = await r.json().catch(() => ({{error: 'Bad response from server'}}));
  if (r.ok) return location.replace('/jobs/' + j.id);
  d.error = true;
  showUpload((j.error || ('Error ' + r.status)) + ' You can upload the file instead:');
}})();
</script>""")


def clean_input(data: dict) -> dict:
    def s(key, limit):
        v = data.get(key)
        return str(v).strip()[:limit] if v not in (None, "") else None
    inp = {"url": s("url", 4000), "title": s("title", 500), "selection": s("selection", 200_000),
           "mode": "video" if data.get("mode") == "video" else "page", "src": s("src", 4000),
           "context": s("context", 2000), "glossary": s("glossary", 2000)}
    at = data.get("at")
    inp["at"] = int(at) if isinstance(at, (int, float)) and at >= 0 else None
    for key in ("url", "src"):
        if inp[key] and urllib.parse.urlparse(inp[key]).scheme not in ("http", "https"):
            if key == "url" and inp["selection"]:
                inp[key] = None
            elif key == "src":
                inp[key] = None
            else:
                raise ValueError("Only http(s) URLs can be summarized.")
    if not inp["url"] and not inp["selection"]:
        raise ValueError("Give a URL or some text.")
    return {k: v for k, v in inp.items() if v is not None}


async def api_create(request: Request):
    if request.headers.get("content-type", "").split(";")[0] != "application/json":
        return JSONResponse({"error": "JSON required"}, status_code=415)
    try:
        inp = clean_input(await request.json())
    except (ValueError, json.JSONDecodeError) as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    job = store.create(inp)
    return JSONResponse({"id": job["id"], "url": f"{base_url(request)}/jobs/{job['id']}"}, status_code=201)


async def receive_upload(request: Request, dest: pathlib.Path) -> tuple[str, str, dict]:
    """Stream the request body to dest/upload<ext>. Returns (stored name, original file name, details)."""
    raw = request.headers.get("x-summarizer-upload")
    if raw is None:
        raise ValueError("Upload details missing.")
    meta = json.loads(urllib.parse.unquote(raw) or "{}")
    original = pathlib.PurePath(str(meta.get("name") or "upload")).name[:200]
    ext = pathlib.PurePath(original).suffix.lower()
    stored = "upload" + (ext if re.fullmatch(r"\.[a-z0-9]{1,5}", ext) else ".bin")
    if int(request.headers.get("content-length") or 0) > MAX_UPLOAD:
        raise ValueError(f"That file is too big (limit {MAX_UPLOAD / 1048576:,.0f} MB).")
    part = dest / "upload.part"
    size = 0
    try:
        with open(part, "wb") as f:
            async for chunk in request.stream():
                size += len(chunk)
                if size > MAX_UPLOAD:
                    raise ValueError(f"That file is too big (limit {MAX_UPLOAD / 1048576:,.0f} MB).")
                f.write(chunk)
        if size == 0:
            raise ValueError("The file was empty.")
        for old in dest.glob("upload.*"):
            if old != part:
                old.unlink()
        part.rename(dest / stored)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    return stored, original, meta


async def api_upload(request: Request):
    """A new job from an uploaded recording."""
    if "x-summarizer-upload" not in request.headers:
        return JSONResponse({"error": "Upload details missing."}, status_code=400)
    try:
        meta = json.loads(urllib.parse.unquote(request.headers["x-summarizer-upload"]) or "{}")
        inp = clean_input({**{k: meta.get(k) for k in ("url", "title", "context", "glossary")},
                           "selection": "-"})    # placeholder so the "URL or text" check passes
    except (ValueError, json.JSONDecodeError) as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    inp.pop("selection")
    inp["mode"] = "upload"
    inp["upload_name"] = pathlib.PurePath(str(meta.get("name") or "upload")).name[:200]
    job = store.create(inp, enqueue=False)
    try:
        stored, _, _ = await receive_upload(request, store.dir(job["id"]))
    except ValueError as e:
        store.delete(job["id"])
        return JSONResponse({"error": str(e)}, status_code=413 if "too big" in str(e) else 400)
    except BaseException:
        store.delete(job["id"])
        raise
    store.requeue(job, input={**inp, "upload": stored})
    return JSONResponse({"id": job["id"], "url": f"{base_url(request)}/jobs/{job['id']}"}, status_code=201)


async def api_job_upload(request: Request):
    """Add a recording to a job whose download failed; the job keeps its title and link."""
    job = store.get(request.path_params["id"])
    if not job:
        return JSONResponse({"error": "not found"}, status_code=404)
    if job["status"] != "failed":
        return JSONResponse({"error": "This summary isn't waiting for a file."}, status_code=409)
    try:
        stored, original, _ = await receive_upload(request, store.dir(job["id"]))
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=413 if "too big" in str(e) else 400)
    store.requeue(job, input={**job["input"], "upload": stored, "upload_name": original})
    return JSONResponse({"id": job["id"]}, status_code=202)


async def api_retry(request: Request):
    job = store.get(request.path_params["id"])
    if not job:
        return JSONResponse({"error": "not found"}, status_code=404)
    if request.headers.get("x-requested-with") != "summarizer":     # not from a form on another site
        return JSONResponse({"error": "bad request"}, status_code=400)
    if job["status"] != "failed":
        return JSONResponse({"error": "Only failed summaries can be retried."}, status_code=409)
    store.requeue(job)
    return JSONResponse({"id": job["id"]}, status_code=202)


def public(job: dict) -> dict:
    j = {k: v for k, v in job.items() if k != "input"}
    j["input"] = {k: v for k, v in job["input"].items() if k != "selection"}
    j["queue_position"] = None
    if job["status"] == "queued":
        ahead = [x for x in store.recent(10_000) if x["status"] in ("queued", "running")
                 and x["created"] < job["created"]]
        j["queue_position"] = len(ahead)
    return j


async def api_list(request: Request):
    return JSONResponse([{k: j[k] for k in ("id", "title", "status", "created")} for j in store.recent(100)])


async def api_job(request: Request):
    job = store.get(request.path_params["id"])
    if not job:
        return JSONResponse({"error": "not found"}, status_code=404)
    if request.method == "DELETE":
        if job["status"] == "running":
            return JSONResponse({"error": "can't delete a running job"}, status_code=409)
        store.delete(job["id"])
        return JSONResponse({"deleted": job["id"]})
    return JSONResponse(public(job))


async def job_page(request: Request):
    job = store.get(request.path_params["id"])
    if not job:
        return page("Not found", "<h1>Not found</h1><p><a href='/'>Home</a></p>", 404)
    jid = job["id"]
    inp = job["input"]
    src = inp.get("url")
    src_html = (f"<a href='{html.escape(src)}' rel=noreferrer target=_blank>{html.escape(src[:100])}</a>"
                if src else f"Uploaded file: {html.escape(inp['upload_name'])}" if inp.get("upload_name")
                else "Selected text")
    if src and inp.get("upload_name"):
        src_html += f" · uploaded file: {html.escape(inp['upload_name'])}"
    at = f" · watching at {fmt(inp['at'])}" if inp.get("at") else ""
    return page(job["title"], f"""<p><a href="/">← All summaries</a></p>
<h1 id=title>{html.escape(str(job['title']))}</h1><p class=muted>{src_html}{at}</p>
<div class=card id=status><b id=stage>{html.escape(job['stage'])}</b> <span id=detail class=muted></span>
<progress id=prog max=1 value="{job['progress']}"></progress><p id=err class=bad></p>
<button class="btn secondary" type=button id=again style="display:none">Try again</button>
<details id=tech style="display:none"><summary class=muted>Technical details</summary><pre id=techtext></pre></details></div>
{fallback_panel(job)}
<div id=links></div>
<iframe id=report title="Summary report" style="display:none;width:100%;height:80vh;border:1px solid var(--line);border-radius:10px" sandbox="allow-same-origin"></iframe>
<p><button class="btn secondary" id=del style="display:none">Delete this summary</button></p>
<script>
const id = {json.dumps(jid)};
let fallbackReady = false;
{UPLOAD_JS}
const labels = {{'summary.pdf': 'PDF', 'summary.md': 'Markdown', 'summary.json': 'Summary JSON',
  'transcript.json': 'Transcript JSON', 'transcript.srt': 'Subtitles (SRT)', 'transcript.txt': 'Transcript text',
  'source.txt': 'Source text', 'report.html': 'Open report'}};
async function poll() {{
  const r = await fetch('/api/jobs/' + id); if (!r.ok) return;
  const j = await r.json();
  document.getElementById('title').textContent = j.title;
  document.title = j.title;
  let stage = j.stage;
  if (j.status === 'queued' && j.queue_position) stage += ' (' + j.queue_position + ' ahead)';
  document.getElementById('stage').textContent = stage;
  document.getElementById('detail').textContent = j.detail || '';
  document.getElementById('prog').value = j.progress;
  if (j.status === 'failed') {{
    document.getElementById('err').textContent = j.error; document.getElementById('prog').style.display = 'none';
    document.getElementById('del').style.display = '';
    if (j.error_detail) {{
      document.getElementById('techtext').textContent = j.error_detail;
      document.getElementById('tech').style.display = '';
    }}
    const retry = async b => {{
      b.disabled = true;
      const r = await fetch('/api/jobs/' + id + '/retry', {{method: 'POST', headers: {{'X-Requested-With': 'summarizer'}}}});
      if (r.ok) location.reload(); else b.disabled = false;
    }};
    if (!{json.dumps(list(FALLBACK_KINDS))}.includes(j.error_kind)) {{
      const a = document.getElementById('again'); a.style.display = ''; a.onclick = () => retry(a);
    }}
    if ({json.dumps(list(FALLBACK_KINDS))}.includes(j.error_kind) && !fallbackReady) {{
      fallbackReady = true;
      document.getElementById('fallback').style.display = '';
      setupUpload('/api/jobs/' + id + '/upload');
      const rb = document.getElementById('retry');
      if (rb) rb.onclick = () => retry(rb);
    }}
  }} else if (j.status === 'done') {{
    document.getElementById('status').style.display = 'none';
    const base = '/jobs/' + id + '/files/';
    document.getElementById('links').innerHTML = '<div class=card><b>Downloads</b><br>' + j.files
      .filter(f => labels[f]).map(f => '<a class="btn' + (f.startsWith('summary') ? '' : ' secondary') +
        '" href="' + base + f + (f === 'report.html' ? '' : '?download=1') + '"' +
        (f === 'report.html' ? ' target=_blank' : '') + '>' + labels[f] + '</a>').join('') +
      '<p class=muted>Finished in ' + j.elapsed + ' s.</p></div>';
    const fr = document.getElementById('report'); fr.src = base + 'report.html'; fr.style.display = '';
    document.getElementById('del').style.display = '';
    return;
  }}
  if (j.status === 'uploading') document.getElementById('stage').textContent = 'Waiting for the upload…';
  if (j.status !== 'failed') setTimeout(poll, 2000);
}}
document.getElementById('del').onclick = async () => {{
  if (!confirm('Delete this summary and its files?')) return;
  const r = await fetch('/api/jobs/' + id, {{method: 'DELETE'}}); if (r.ok) location.href = '/';
}};
poll();
</script>""")


CONTENT_TYPES = {".md": "text/markdown; charset=utf-8", ".json": "application/json", ".pdf": "application/pdf",
                 ".srt": "text/plain; charset=utf-8", ".txt": "text/plain; charset=utf-8",
                 ".html": "text/html; charset=utf-8", ".jpg": "image/jpeg"}


async def job_file(request: Request):
    job = store.get(request.path_params["id"])
    rel = request.path_params["path"]
    if not job or not re.fullmatch(r"(images/)?[\w.-]+", rel) or ".." in rel:
        return Response("Not found", status_code=404)
    path = store.dir(job["id"]) / rel
    if not path.is_file() or path.name == "job.json":
        return Response("Not found", status_code=404)
    headers = {}
    if path.suffix == ".html":
        headers["Content-Security-Policy"] = "default-src 'none'; img-src 'self' data:; style-src 'unsafe-inline'"
    if request.query_params.get("download"):
        slug = re.sub(r"[^\w-]+", "-", str(job["title"]))[:60].strip("-") or job["id"]
        headers["Content-Disposition"] = f'attachment; filename="{slug}{path.suffix}"'
    return FileResponse(path, media_type=CONTENT_TYPES.get(path.suffix, "application/octet-stream"),
                        headers=headers)


async def healthz(request: Request):
    return JSONResponse({"ok": True, "queued": store.queue.qsize()})


app = Starlette(
    routes=[
        Route("/", home),
        Route("/login", login, methods=["GET", "POST"]),
        Route("/bookmarklet", bookmarklet),
        Route("/submit", submit),
        Route("/healthz", healthz),
        Route("/api/jobs", api_create, methods=["POST"]),
        Route("/api/jobs", api_list, methods=["GET"]),
        Route("/api/upload", api_upload, methods=["POST"]),
        Route("/api/jobs/{id}", api_job, methods=["GET", "DELETE"]),
        Route("/api/jobs/{id}/upload", api_job_upload, methods=["POST"]),
        Route("/api/jobs/{id}/retry", api_retry, methods=["POST"]),
        Route("/jobs/{id}", job_page),
        Route("/jobs/{id}/files/{path:path}", job_file),
    ],
    middleware=[Middleware(Guard)],
)


def main():
    if HOST not in ("127.0.0.1", "localhost", "::1") and not TOKEN:
        print("Warning: listening on the network without SUMMARIZER_TOKEN; anyone who can reach "
              f"{HOST}:{PORT} can use it.", file=sys.stderr)
    store.load()
    threading.Thread(target=worker, daemon=True).start()
    threading.Thread(target=janitor, daemon=True).start()
    print(f"Media Summarizer on http://{HOST}:{PORT}/  (data: {DATA}, LLM: {LLM_MODEL} at {API_BASE})",
          file=sys.stderr)
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")


if __name__ == "__main__":
    main()
