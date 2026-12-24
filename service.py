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
import contextvars
import copy
import hashlib
import hmac
import html
import json
import os
import pathlib
import queue
import re
import secrets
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
from starlette.concurrency import run_in_threadpool
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

import contentcheck
import summarize

HERE = pathlib.Path(__file__).parent


# --------------------------------------------------------------------------- configuration

def env(name, default=None):
    v = os.environ.get(name)
    return v if v not in (None, "") else default


HOST = env("SUMMARIZER_HOST", "127.0.0.1")
PORT = int(env("SUMMARIZER_PORT", "8537"))
DATA = pathlib.Path(env("SUMMARIZER_DATA", "~/.local/share/media-summarizer")).expanduser()
# Who may sign in: a regular expression the whole (lower-cased) email address must match, e.g.
# '[^@]+@example\.com' or 'you@example\.com|partner@example\.org'. Required: without a usable pattern
# the service shows a setup page instead of the app (see email_policy).
EMAIL_PATTERN = env("SUMMARIZER_EMAIL_PATTERN")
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
# Upload pre-check: the browser hashes the file and samples frames at times the server picks; the
# server classifies them and issues a signed, single-use ticket bound to the file's hash and size.
# After the upload the server checks the real file again (see check_upload).
PRECHECK = env("SUMMARIZER_UPLOAD_PRECHECK", "1") == "1"
NSFW_MODEL = env("SUMMARIZER_NSFW_MODEL", "Falconsai/nsfw_image_detection")
NSFW_LABELS = {x.strip().lower() for x in env("SUMMARIZER_NSFW_LABELS", "nsfw,porn,hentai").split(",") if x.strip()}
NSFW_THRESHOLD = float(env("SUMMARIZER_NSFW_THRESHOLD", "0.8"))
NSFW_MIN_FRAMES = int(env("SUMMARIZER_NSFW_MIN_FRAMES", "2"))    # frames over the threshold to reject
TICKET_SECONDS = 15 * 60
MAX_TEXT = 150_000                                   # characters of page/selection text sent to the model
JOBS = DATA / "jobs"
JOB_ID = re.compile(r"^[0-9a-f]{12}$")
USER_COOKIE = "ms_user"
CURRENT_USER: contextvars.ContextVar = contextvars.ContextVar("user", default=None)


def _signing_key() -> bytes:
    """Signs sign-in cookies and upload tickets. Kept in DATA so a restart doesn't sign everyone out."""
    if env("SUMMARIZER_SIGNING_KEY"):
        return env("SUMMARIZER_SIGNING_KEY").encode()
    path = DATA / "signing.key"
    try:
        return bytes.fromhex(path.read_text().strip())
    except (OSError, ValueError):
        pass
    DATA.mkdir(parents=True, exist_ok=True)
    key = secrets.token_bytes(32)
    tmp = path.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(key.hex())
    tmp.replace(path)
    return key


SIGNING_KEY = _signing_key()
EMAIL_SHAPE = re.compile(r"[^@\s]{1,64}@[^@\s]+\.[^@\s]+")


def email_policy() -> tuple:
    """(compiled pattern, None), or (None, what's wrong). A pattern that accepts an address at a domain
    nobody can own is treated as missing: it would let anyone in."""
    if not EMAIL_PATTERN:
        return None, "SUMMARIZER_EMAIL_PATTERN is not set."
    try:
        rx = re.compile(EMAIL_PATTERN, re.IGNORECASE)
    except re.error as e:
        return None, f"SUMMARIZER_EMAIL_PATTERN is not a valid regular expression ({e})."
    probes = ("nobody@example.invalid", f"x{secrets.token_hex(4)}@{secrets.token_hex(6)}.invalid")
    if any(rx.fullmatch(p) for p in probes):
        return None, ("SUMMARIZER_EMAIL_PATTERN is too broad: it accepts made-up addresses such as "
                      "nobody@example.invalid, so anyone could sign in.")
    return rx, None


EMAIL_RX, SETUP_PROBLEM = email_policy()
SID_COOKIE = "ms_sid"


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

    def create(self, inp: dict, owner: str, enqueue: bool = True) -> dict:
        job_id = uuid.uuid4().hex[:12]
        job = {"id": job_id, "owner": owner, "created": time.time(), "status": "queued" if enqueue else "uploading",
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

    def set(self, job_id: str, **kw):
        with self.lock:
            if job_id in self.jobs:
                self.update(self.jobs[job_id], **kw)

    def get(self, job_id: str):
        """A snapshot copy, safe to serialise while the worker updates the job."""
        with self.lock:
            job = self.jobs.get(job_id)
            return copy.deepcopy(job) if job else None

    def recent(self, n: int = 50, owner: str = None) -> list[dict]:
        """Newest first; only `owner`'s jobs if given."""
        with self.lock:
            jobs = [j for j in self.jobs.values() if owner is None or j.get("owner") == owner]
            return sorted(jobs, key=lambda j: j["created"], reverse=True)[:n]

    def claim_unowned(self, owner: str) -> int:
        """Jobs from before accounts existed go to the first account created."""
        with self.lock:
            mine = [j for j in self.jobs.values() if not j.get("owner")]
            for j in mine:
                self.update(j, owner=owner)
        return len(mine)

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


def check_upload(job: dict, media: pathlib.Path):
    """The authoritative content check, on the bytes that were uploaded.

    1. Frames at the times the browser sampled must match what it sent (perceptual hash), so a
       harmless decoy can't stand in for the real file.
    2. Frames at random times the browser never saw are classified along with them."""
    pre = job["input"].get("precheck") or {}
    store.update(job, stage="Checking the upload", progress=0.15)
    try:
        info = contentcheck.probe(media)
    except Exception as e:
        raise JobError("The server couldn't open that file to check it.", "content_unreadable", str(e))
    if not info["video"]:
        if pre.get("hashes"):
            raise JobError("The uploaded file doesn't match the one that was checked.", "mismatch")
        store.update(job, stage="Upload check: audio only, no frames to check")
        return
    duration = info["duration"] or 1.0
    rng = secrets.SystemRandom()
    claimed = [float(x) for x in pre.get("times") or []]
    extra = sorted(round(rng.uniform(0, max(duration - 0.1, 0.01)), 2)
                   for _ in range(min(48, max(16, int(duration / 30)))))
    try:
        imgs = contentcheck.frames_at(media, claimed + extra)
    except Exception as e:
        raise JobError("The server couldn't decode the video to check it, so it can't be accepted.",
                       "content_unreadable", str(e))
    if claimed:
        dists = [contentcheck.best_distance(int(h), im) for h, im in zip(pre["hashes"], imgs)]
        # Measured: Chrome's frames vs the server's differ by 0-4 bits (of 64); frames from elsewhere
        # in the same talk, with the same stage and slide style, differ by 8-26.
        matched = sum(x <= 6 for x in dists)
        store.update(job, stage=f"Upload check: {matched}/{len(dists)} sampled frames match the browser's")
        print(json.dumps({"audit": "upload_frames_compared", "job": job["id"], "sha256": pre.get("sha256"),
                          "distances": dists}), file=sys.stderr, flush=True)
        if matched < 0.8 * len(dists):
            print(json.dumps({"audit": "upload_mismatch", "job": job["id"], "sha256": pre.get("sha256"),
                              "distances": dists}), file=sys.stderr, flush=True)
            raise JobError("The uploaded file doesn't match the one that was checked.", "mismatch")
    sc = contentcheck.scores(imgs, NSFW_MODEL, NSFW_LABELS)
    if flagged(sc):
        print(json.dumps({"audit": "upload_rejected", "job": job["id"], "sha256": pre.get("sha256"),
                          "frames": len(sc), "over": sum(s >= NSFW_THRESHOLD for s in sc),
                          "max": round(max(sc), 3)}), file=sys.stderr, flush=True)
        raise JobError("This video appears to contain sexual content, which isn't allowed here. The file "
                       "has been deleted.", "content")
    store.update(job, stage=f"Upload check passed ({len(sc)} frames, highest score {max(sc):.2f})")


def run_upload(job: dict):
    d = store.dir(job["id"])
    inp = job["input"]
    media = d / inp["upload"]
    if not media.is_file():
        raise JobError("The uploaded file is no longer on the server. Please upload it again.", "upload_missing")
    if PRECHECK:
        try:
            check_upload(job, media)
        except JobError as e:
            if e.kind in ("content", "mismatch", "content_unreadable"):
                media.unlink(missing_ok=True)     # never keep or process a file that failed the check
            raise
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
            try:
                process(job)
            except Exception:          # e.g. the job's folder vanished: never let the worker die
                traceback.print_exc()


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
body.app { max-width: none; padding: 0; display: flex; min-height: 100vh; }
.side { width: 290px; flex: none; border-right: 1px solid var(--line); background: var(--card);
        position: sticky; top: 0; height: 100vh; overflow-y: auto; padding: 16px 10px; }
.side .brand { display: block; font-weight: 700; color: var(--fg); text-decoration: none; padding: 0 8px 10px; }
.side .new { display: block; text-align: center; margin: 0 4px 12px; }
.side nav a { display: flex; gap: 8px; padding: 6px 8px; border-radius: 8px; color: var(--fg); text-decoration: none;
              font-size: .9rem; line-height: 1.3; }
.side nav a:hover { background: var(--bg); } .side nav a.cur { background: var(--bg); font-weight: 600; }
.side nav .t { flex: 1; overflow: hidden; overflow-wrap: anywhere; display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; }
.side nav .d { color: var(--muted); font-size: .78rem; white-space: nowrap; }
.side .empty { padding: 6px 8px; }
.side nav a { position: relative; }
.side nav .hide { display: none; position: absolute; right: 6px; bottom: 5px; padding: 2px 4px; border: 1px solid var(--line);
                  border-radius: 6px; background: var(--bg); color: var(--muted); cursor: pointer; line-height: 0; }
.side nav .hide svg { width: 14px; height: 14px; }
.side nav a:hover .hide, .side nav .hide:focus { display: block; } .side nav .hide:hover { color: var(--accent); border-color: var(--accent); }
@media (hover: none) { .side nav .hide { display: block; } }
.side details.hiddenjobs { margin-top: 10px; border-top: 1px solid var(--line); padding-top: 6px; }
.side details.hiddenjobs summary { cursor: pointer; padding: 4px 8px; font-size: .85rem; }
.side details.hiddenjobs a { opacity: .7; }
#notice { position: fixed; right: 18px; bottom: 18px; max-width: 380px; padding: 10px 14px; border-radius: 10px;
          background: var(--fg); color: var(--bg); font-size: .9rem; box-shadow: 0 6px 20px rgba(0,0,0,.2); z-index: 20; }
main { flex: 1; min-width: 0; padding: 0 28px 64px; }
main > .page { max-width: 900px; }
body.noside .side { display: none; }
.top { position: sticky; top: 0; z-index: 5; display: flex; flex-wrap: wrap; align-items: center; gap: 6px 8px;
       padding: 10px 0; margin-bottom: 14px; background: var(--bg); border-bottom: 1px solid var(--line);
       font-size: .85rem; }
.top .sp { flex: 1; }
.top .crumb { color: var(--muted); text-decoration: none; margin-left: 4px; } .top .crumb:hover { color: var(--accent); }
.iconbtn { display: inline-flex; align-items: center; gap: 5px; padding: 3px 9px; border: 1px solid var(--line);
           border-radius: 7px; color: var(--muted); background: var(--bg); text-decoration: none; font: inherit;
           font-size: .8rem; line-height: 1.5; cursor: pointer; white-space: nowrap; }
.iconbtn:hover { color: var(--accent); border-color: var(--accent); }
.iconbtn.danger:hover { color: var(--bad); border-color: var(--bad); }
.iconbtn svg { width: 15px; height: 15px; flex: none; }
details.menu { position: relative; } details.menu > summary { list-style: none; } details.menu > summary::-webkit-details-marker { display: none; }
details.menu .list { position: absolute; right: 0; top: calc(100% + 4px); background: var(--bg); border: 1px solid var(--line);
                     border-radius: 8px; padding: 4px; min-width: 150px; box-shadow: 0 6px 20px rgba(0,0,0,.12); }
details.menu .list a { display: block; padding: 5px 10px; border-radius: 6px; color: var(--fg); text-decoration: none; }
details.menu .list a:hover { background: var(--card); }
details.menu .list .who { margin: 4px 10px 8px; font-size: .8rem; color: var(--muted); overflow-wrap: anywhere; }
details.menu .list .who b { color: var(--fg); font-weight: 600; }
details.menu .list form { margin: 0; }
details.menu .list button { display: block; width: 100%; text-align: left; padding: 5px 10px; border: 0;
                            border-radius: 6px; background: none; color: var(--fg); font: inherit; cursor: pointer; }
details.menu .list button:hover { background: var(--card); color: var(--bad); }
details.menu.user .list { min-width: 200px; }
.top .avatar { width: 28px; height: 28px; border-radius: 50%; display: inline-flex; align-items: center; justify-content: center;
               background: var(--accent); color: #fff; font-weight: 700; font-size: .85rem; cursor: pointer; margin-left: 4px; }
.top .avatar:hover { filter: brightness(1.1); }
.signin { max-width: 460px; margin: 10vh auto 0; }
article.report { max-width: 900px; margin: 0 auto; }
@media (max-width: 760px) { body.app { display: block; } .side { width: auto; height: auto; max-height: 38vh;
        position: static; border-right: 0; border-bottom: 1px solid var(--line); } main { padding: 18px 14px 48px; } }
img[alt="Cover"] { float: left; width: 44%; max-width: 440px; margin: 6px 22px 10px 0; }
h2 { clear: both; }
@media (max-width: 600px) { img[alt="Cover"] { float: none; width: 100%; max-width: none; margin: 0 0 12px; } }
.bmrow { display: flex; flex-wrap: wrap; gap: 6px 12px; align-items: center; margin: 4px 0 18px; }
.bmrow details { flex-basis: 100%; } .bmrow details[open] { margin-top: 6px; }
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
img[alt="Cover"] { float: left; width: 45%; margin: 2pt 12pt 6pt 0; } h2 { clear: both; }
"""


def report_page(title: str, body: str, pdf: bool = False, head: str = "", body_class: str = "") -> str:
    return (f"<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' "
            f"content='width=device-width, initial-scale=1'><title>{html.escape(title)}</title>{head}"
            f"<style>{PDF_CSS if pdf else CSS}</style></head>"
            f"<body{f' class={body_class}' if body_class else ''}>{body}</body></html>")


ICON_COLORS = {"queued": "#d4a017", "uploading": "#d4a017", "running": "#d4a017", "done": "#1f9d55",
               "failed": "#d64541"}
_icons: dict[str, bytes] = {}


def icon_png(status: str) -> bytes:
    """32px favicon: a page of text, plus a status dot on job pages. PNG because Safari ignores SVG
    favicons. Drawn large and scaled down for smooth edges."""
    if status not in _icons:
        from PIL import Image, ImageDraw
        s = 128
        im = Image.new("RGBA", (s, s), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        d.rounded_rectangle((14, 4, 114, 124), radius=16, fill="#0a66c2")
        for y, w in ((30, 70), (52, 70), (74, 70), (96, 44)):
            d.rounded_rectangle((30, y, 30 + w, y + 10), radius=5, fill="white")
        if status in ICON_COLORS:
            d.ellipse((66, 66, 126, 126), fill=ICON_COLORS[status], outline="white", width=8)
        buf = __import__("io").BytesIO()
        im.resize((32, 32), Image.Resampling.LANCZOS).save(buf, "PNG")
        _icons[status] = buf.getvalue()
    return _icons[status]


async def icon(request: Request):
    status = request.path_params["status"]
    if status != "app" and status not in ICON_COLORS:
        return Response("Not found", status_code=404)
    return Response(icon_png(status), media_type="image/png", headers={"Cache-Control": "max-age=86400"})


def icon_link(status: str = "app") -> str:
    return f"<link rel=icon id=favicon type=image/png href='/icons/{status}.png'>"


def page(title: str, body: str, status: int = 200) -> HTMLResponse:
    return HTMLResponse(report_page(title, body, head=icon_link()), status_code=status)


def sidebar(current: str = None) -> str:
    def item(j):
        hidden = bool(j.get("hidden"))
        return (f"<a href='/jobs/{j['id']}' data-id='{j['id']}'{' class=cur' if j['id'] == current else ''}>"
                f"<span class=s>{STATUS_ICON.get(j['status'], '')}</span><span class=t>{html.escape(str(j['title'])[:160])}</span>"
                f"<span class=d>{time.strftime('%d %b', time.localtime(j['created']))}</span>"
                f"<button type=button class=hide data-hide='{'0' if hidden else '1'}' "
                f"title='{'Restore to the list' if hidden else 'Move to the bottom (hide)'}' "
                f"aria-label='{'Restore' if hidden else 'Hide'}'>{ICONS['restore' if hidden else 'hide']}</button></a>")
    jobs = store.recent(200, CURRENT_USER.get())
    shown = [j for j in jobs if not j.get("hidden")]
    hidden = [j for j in jobs if j.get("hidden")]
    items = "".join(map(item, shown)) or ("<p class='muted empty'>No summaries yet.</p>" if not hidden else "")
    if hidden:
        is_open = " open" if any(j["id"] == current for j in hidden) else ""
        items += (f"<details class=hiddenjobs{is_open}><summary class=muted>Hidden ({len(hidden)})</summary>"
                  + "".join(map(item, hidden)) + "</details>")
    return (f"<aside class=side><a class=brand href='/'>📝 Media Summarizer</a>"
            f"<a class='btn new' href='/'>+ New summary</a><nav id=jobs>{items}</nav></aside>")


# Keeps the sidebar's status icons and titles current while anything is queued or running.
SIDEBAR_JS = """
(() => {
  const icons = %s;
  const tick = async () => {
    const r = await fetch('/api/jobs'); if (!r.ok) return;
    const jobs = await r.json();
    const nav = document.getElementById('jobs');
    for (const j of jobs) {
      const a = nav.querySelector('[data-id="' + j.id + '"]');
      if (!a) { if (!nav.querySelector('[data-id]')) nav.innerHTML = ''; location.pathname === '/' && location.reload(); continue; }
      a.querySelector('.s').textContent = icons[j.status] || '';
      a.querySelector('.t').textContent = j.title;
    }
    if (jobs.some(j => ['queued', 'running', 'uploading'].includes(j.status))) setTimeout(tick, 4000);
  };
  if (document.querySelector('#jobs [data-id]')) tick();
  // Hide / restore: from a sidebar item's button or the toolbar's (anything with data-hide).
  document.addEventListener('click', async (e) => {
    const b = e.target.closest('[data-hide]'); if (!b) return;
    e.preventDefault(); e.stopPropagation();
    const id = b.dataset.job || b.closest('[data-id]').dataset.id;
    const r = await fetch('/api/jobs/' + id + '/hide', {method: 'POST', headers: {'content-type': 'application/json'},
                                                       body: JSON.stringify({hidden: b.dataset.hide === '1'})});
    if (r.ok) location.reload();
  });
  document.getElementById('sidetoggle').onclick = () =>
    localStorage.setItem('ms_side', document.body.classList.toggle('noside') ? '0' : '1');
})();
"""


_SVG = ("<svg viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='2' stroke-linecap='round' "
        "stroke-linejoin='round' aria-hidden='true'>{}</svg>")
ICONS = {
    "sidebar": _SVG.format("<rect x='3' y='4' width='18' height='16' rx='2'/><path d='M9 4v16'/>"),
    "download": _SVG.format("<path d='M12 4v11'/><path d='m7 10 5 5 5-5'/><path d='M5 20h14'/>"),
    "text": _SVG.format("<path d='M6 3h9l4 4v14H6z'/><path d='M9 12h7M9 16h7'/>"),
    "open": _SVG.format("<path d='M14 4h6v6'/><path d='M20 4 11 13'/><path d='M18 14v6H4V6h6'/>"),
    "user": _SVG.format("<circle cx='12' cy='8' r='4'/><path d='M4 21c0-4 4-6 8-6s8 2 8 6'/>"),
    "hide": _SVG.format("<path d='M3 3l18 18'/><path d='M10.6 6.1A9.8 9.8 0 0 1 12 6c5 0 8.5 4 9.5 6a13 13 0 0 1-2.6 3.4'/>"
                        "<path d='M6.6 6.6C4.6 7.9 3.2 9.8 2.5 12c1 2 4.5 6 9.5 6 1.9 0 3.6-.6 5-1.5'/><path d='M9.9 9.9a3 3 0 0 0 4.2 4.2'/>"),
    "restore": _SVG.format("<path d='M2.5 12C3.5 10 7 6 12 6s8.5 4 9.5 6c-1 2-4.5 6-9.5 6s-8.5-4-9.5-6z'/><circle cx='12' cy='12' r='3'/>"),
    "share": _SVG.format("<path d='M4 6h16v12H4z'/><path d='m4 7 8 6 8-6'/>"),
    "trash": _SVG.format("<path d='M4 7h16'/><path d='M10 11v6M14 11v6'/><path d='M6 7l1 13h10l1-13'/>"
                         "<path d='M9 7V4h6v3'/>"),
}


def user_menu() -> str:
    email = CURRENT_USER.get()
    if not email:
        return ""
    e = html.escape(email)
    initial = html.escape(email[:1].upper())
    return (f"<details class='menu user'><summary class=avatar title='Signed in as {e}' aria-label='Account: {e}'>"
            f"{initial}</summary><div class=list><p class=who>Signed in as<br><b>{e}</b></p>"
            "<form method=post action=/signout><button type=submit>Sign out</button></form></div></details>")


def app_page(title: str, body: str, current: str = None, status: str = "app", code: int = 200,
             top_left: str = "", top_right: str = "") -> HTMLResponse:
    """The app layout: summaries in a sidebar on the left (can be hidden; the browser remembers), a slim
    toolbar across the top of the right pane, then the page."""
    body = ("<script>if (localStorage.getItem('ms_side') === '0') document.body.classList.add('noside')</script>"
            f"{sidebar(current)}<main><header class=top><button class=iconbtn id=sidetoggle type=button "
            f"title='Hide or show the list of summaries' aria-label='Toggle sidebar'>{ICONS['sidebar']}</button>"
            f"{top_left}<span class=sp></span>{top_right}{user_menu()}</header>{body}</main>"
            f"<script>{SIDEBAR_JS % json.dumps(STATUS_ICON)}</script>")
    return HTMLResponse(report_page(title, body, head=icon_link(status), body_class="app"), status_code=code)


def base_url(request: Request) -> str:
    return (PUBLIC_URL or str(request.base_url)).rstrip("/")


# --------------------------------------------------------------------------- auth

def user_cookie(email: str) -> str:
    body = base64.urlsafe_b64encode(email.encode()).decode().rstrip("=")
    return body + "." + hmac.new(SIGNING_KEY, b"user:" + body.encode(), hashlib.sha256).hexdigest()


def signed_in(request: Request):
    """The signed-in email address, or None. An account stops working if it's removed from users.json
    or the pattern no longer allows it."""
    body, _, sig = request.cookies.get(USER_COOKIE, "").partition(".")
    if not body or not hmac.compare_digest(
            sig, hmac.new(SIGNING_KEY, b"user:" + body.encode(), hashlib.sha256).hexdigest()):
        return None
    try:
        email = base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)).decode()
    except ValueError:
        return None
    return email if EMAIL_RX and EMAIL_RX.fullmatch(email) and users.exists(email) else None


class Users:
    """Accounts in DATA/users.json: just email addresses. There are no passwords and no email
    verification; the pattern is the only gate (fine on a home network, not on the internet)."""

    def __init__(self):
        self.lock = threading.Lock()
        self.path = DATA / "users.json"
        self.users: dict[str, dict] = {}

    def load(self):
        try:
            self.users = json.loads(self.path.read_text())
        except (OSError, json.JSONDecodeError):
            self.users = {}

    def exists(self, email: str) -> bool:
        return email in self.users

    def add(self, email: str) -> bool:
        """True if this created the account."""
        with self.lock:
            if email in self.users:
                return False
            self.users[email] = {"created": time.time()}
            DATA.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.users, indent=1))
            tmp.replace(self.path)
            return True


users = Users()


def safe_next(nxt) -> str:
    nxt = str(nxt or "/")
    return nxt if nxt.startswith("/") and not nxt.startswith("//") and "\\" not in nxt else "/"


def signin_page(nxt: str = "/", error: str = "", email: str = "", code: int = 200) -> HTMLResponse:
    err = f"<p class=bad>{html.escape(error)}</p>" if error else ""
    return page("Sign in · Media Summarizer", f"""<div class=signin><h1>📝 Media Summarizer</h1>
<p class=muted>Summaries of videos, talks and web pages, made on this server.</p>
<div class=card><form method=post action=/signin id=f>
<label for=e>Email address</label>
<input id=e name=email type=email required autofocus autocomplete=email value="{html.escape(email)}">
<input type=hidden name=next id=n value="{html.escape(nxt)}">{err}
<p><button class=btn>Continue</button></p></form>
<p class=muted>New here? Continuing creates your account. Use the same address on your other
computers to see your summaries there. There's no password: this server only accepts the addresses
its owner allows.</p></div></div>
<script>document.getElementById('f').onsubmit = () => {{ document.getElementById('n').value += location.hash }}</script>""",
                code)


def setup_page() -> HTMLResponse:
    return page("Setup needed · Media Summarizer", f"""<div class=signin><h1>📝 Media Summarizer: setup needed</h1>
<div class=card><p class=bad>{html.escape(SETUP_PROBLEM)}</p>
<p>Whoever runs this server needs to set <code>SUMMARIZER_EMAIL_PATTERN</code> to a regular expression
that the whole email address must match, then restart the service. For example:</p>
<pre>SUMMARIZER_EMAIL_PATTERN='[^@]+@example\\.com'
SUMMARIZER_EMAIL_PATTERN='you@example\\.com|partner@example\\.org'</pre>
<p class=muted>In a systemd env file, keep the single quotes so the backslashes survive.</p></div></div>""", 503)


async def signin(request: Request):
    if request.method != "POST":
        return RedirectResponse("/", status_code=303)
    form = await request.form()
    nxt = safe_next(form.get("next"))
    email = str(form.get("email", "")).strip().lower()
    if len(email) > 254 or not EMAIL_SHAPE.fullmatch(email):
        return signin_page(nxt, "That doesn't look like an email address.", email, 400)
    if not EMAIL_RX.fullmatch(email):
        print(json.dumps({"audit": "signin-refused", "t": time.strftime("%Y-%m-%dT%H:%M:%S"),
                          "ip": request.client.host if request.client else None}), file=sys.stderr, flush=True)
        return signin_page(nxt, "That address can't be used on this server. Check it, or ask whoever "
                                "runs the server to allow it.", email, 403)
    if users.add(email):
        claimed = store.claim_unowned(email) if len(users.users) == 1 else 0
        print(json.dumps({"audit": "account-created", "t": time.strftime("%Y-%m-%dT%H:%M:%S"),
                          "claimed_jobs": claimed}), file=sys.stderr, flush=True)
    resp = RedirectResponse(nxt, status_code=303)
    resp.set_cookie(USER_COOKIE, user_cookie(email), max_age=400 * 86400, httponly=True, samesite="lax",
                    secure=request.url.scheme == "https")
    return resp


async def signout(request: Request):
    resp = RedirectResponse("/", status_code=303)
    resp.delete_cookie(USER_COOKIE)
    return resp


class Guard(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        path = request.url.path
        open_paths = path in ("/healthz", "/favicon.ico") or path.startswith("/icons/")
        user = signed_in(request) if EMAIL_RX else None
        CURRENT_USER.set(user)              # copied into the request's task by call_next
        if SETUP_PROBLEM and not open_paths:
            resp = (JSONResponse({"error": "setup needed", "detail": SETUP_PROBLEM}, status_code=503)
                    if path.startswith("/api/") else setup_page())
        elif open_paths or user or path in ("/signin", "/signout"):
            resp = await call_next(request)
        elif path.startswith("/api/"):
            resp = JSONResponse({"error": "sign in first"}, status_code=401)
        elif request.method == "GET" and not path.startswith("/static/"):
            # Any page: sign in right here, then come back to it (the form adds the URL's #fragment,
            # which is how the bookmarklet passes what to summarise).
            resp = signin_page(path + (f"?{request.url.query}" if request.url.query else ""))
        else:
            resp = JSONResponse({"error": "sign in first"}, status_code=401)
        if not request.cookies.get(SID_COOKIE) and isinstance(resp, (HTMLResponse, RedirectResponse)):
            resp.set_cookie(SID_COOKIE, secrets.token_urlsafe(18), max_age=400 * 86400, httponly=True,
                            samesite="lax", secure=request.url.scheme == "https")
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("Referrer-Policy", "no-referrer")
        resp.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        return resp


def own_job(request: Request):
    """The job in the URL if it belongs to the signed-in user (others' jobs look like missing ones)."""
    job = store.get(request.path_params["id"])
    return job if job and job.get("owner") == CURRENT_USER.get() else None


# --------------------------------------------------------------------------- pages and API

def upload_zone(prompt: str = "Drop a video or audio file here, or click to choose one") -> str:
    return (f"<label class=drop id=upzone>📁 <b>{html.escape(prompt)}</b><br><span class=muted>Video gives "
            "you screenshots too; audio only is smaller and quicker to upload.</span>"
            "<input type=file id=upfile accept='video/*,audio/*,.mkv,.mov,.m4a,.opus,.flac' hidden></label>"
            "<progress id=upbar max=1 value=0 style='display:none'></progress><p id=upmsg class=muted></p>"
            + ("<script src='/static/hash-wasm/index.umd.js'></script>" if PRECHECK else ""))


# Sends the file as the raw request body (no multipart, no temp files) with its details in a header.
# The custom header also means another site can't make the browser send an upload here.
# With PRECHECK on it first hashes the file (hash-wasm, streaming: crypto.subtle needs HTTPS and
# reads whole files into memory), samples frames at the times the server asks for, and gets a ticket.
PRECHECK_JS = """
async function sha256File(file, progress) {
  const h = await hashwasm.createSHA256(); h.init();
  const step = 8 << 20;
  for (let o = 0; o < file.size; o += step) {
    h.update(new Uint8Array(await file.slice(o, o + step).arrayBuffer()));
    progress(Math.min(1, (o + step) / file.size));
  }
  return h.digest('hex');
}
function openMedia(file) {
  return new Promise(resolve => {
    const v = document.createElement('video');
    v.muted = true; v.preload = 'auto'; v.playsInline = true;
    const done = r => { clearTimeout(timer); resolve(r); };
    const timer = setTimeout(() => done({undecodable: true}), 20000);
    v.onloadeddata = () => done({v, duration: isFinite(v.duration) ? v.duration : 0, video: v.videoWidth > 0});
    v.onerror = () => done({undecodable: true});
    v.src = URL.createObjectURL(file);
  });
}
function grabFrame(v, t, width) {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error('seek timed out')), 15000);
    v.onseeked = () => {
      clearTimeout(timer);
      const c = document.createElement('canvas');
      c.width = width; c.height = Math.max(1, Math.round(v.videoHeight * width / v.videoWidth));
      c.getContext('2d').drawImage(v, 0, 0, c.width, c.height);
      resolve(c.toDataURL('image/jpeg', 0.85).split(',')[1]);
    };
    v.currentTime = t;
  });
}
async function precheck(file, say) {
  const post = async (url, body) => {
    const r = await fetch(url, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(j.error || ('Check failed (error ' + r.status + ')'));
    return j;
  };
  const sha256 = await sha256File(file, f => say('Checking the file: reading ' + Math.round(100 * f) + '%'));
  say('Checking the file: opening it');
  const m = await openMedia(file);
  const ch = await post('/api/precheck', {sha256, size: file.size, name: file.name,
                                          duration: m.duration || 0, video: !!m.video});
  const frames = [];
  if (m.video && ch.times.length) {
    try {
      for (const t of ch.times) {
        say('Checking the file: frame ' + (frames.length + 1) + ' of ' + ch.times.length);
        frames.push(await grabFrame(m.v, t, ch.width));
      }
    } catch (e) { frames.length = 0; }       // the server checks the whole file after upload anyway
  }
  if (m.v) URL.revokeObjectURL(m.v.src);
  say('Checking the file: sending ' + frames.length + ' sample frames');
  return (await post('/api/precheck/' + ch.challenge + '/frames', {frames})).ticket;
}
"""

UPLOAD_JS = """
function setupUpload(endpoint, meta) {
  const zone = document.getElementById('upzone'), input = document.getElementById('upfile'),
        bar = document.getElementById('upbar'), msg = document.getElementById('upmsg');
  const fail = text => { msg.className = 'bad'; msg.textContent = text; bar.style.display = 'none'; };
  const send = async file => {
    if (!file) return;
    bar.style.display = 'none'; msg.className = 'muted';
    let ticket = null;
    if (window.PRECHECK) {
      try { ticket = await precheck(file, text => { msg.textContent = text; }); }
      catch (e) { return fail(e.message); }
    }
    const x = new XMLHttpRequest();
    x.open('POST', endpoint);
    if (ticket) x.setRequestHeader('X-Upload-Ticket', ticket);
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
  input.onchange = () => { send(input.files[0]); input.value = ''; };
  zone.ondragover = e => { e.preventDefault(); zone.classList.add('over'); };
  zone.ondragleave = () => zone.classList.remove('over');
  zone.ondrop = e => { e.preventDefault(); zone.classList.remove('over'); send(e.dataTransfer.files[0]); };
}
"""


def copy_cmd(cmd: str) -> str:
    return (f"<div class=cmd><pre>{html.escape(cmd)}</pre><button class='btn secondary' type=button "
            "onclick=\"navigator.clipboard.writeText(this.previousElementSibling.textContent);"
            "this.textContent='Copied'\">Copy</button></div>")


def upload_js() -> str:
    return f"window.PRECHECK = {'true' if PRECHECK else 'false'};\n" + PRECHECK_JS + UPLOAD_JS


FALLBACK_KINDS = ("blocked", "signin", "geo", "unsupported", "download", "decode", "upload_missing",
                  "mismatch", "content_unreadable")
NO_RETRY_KINDS = ("content",)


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
    return app_page("Media Summarizer", f"""<div class=page><h1>New summary</h1>
{bookmarklet_row(base_url(request))}
<div class=card><form id=f>
<label for=u>URL (video, podcast or web page)</label><input id=u type=url placeholder="https://...">
<label for=s>…or paste text</label><textarea id=s></textarea>
<label>…or upload a recording</label>{upload_zone()}
<details><summary class=muted>Options</summary>
<label for=c>Context (what is this?)</label><input id=c placeholder="e.g. weekly team meeting about the Q3 launch">
<label for=g>Glossary (names and terms to spell correctly)</label><input id=g placeholder="e.g. Kubernetes, Ana Ruiz, SEG-Y">
</details><p><button class=btn>Summarize</button> <span id=err class=bad></span></p></form></div>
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
{upload_js()}
setupUpload('/api/upload', () => {{
  const v = id => document.getElementById(id).value.trim();
  return {{url: v('u'), context: v('c'), glossary: v('g')}};
}});
</script></div>""")


def bookmarklet_js(origin: str) -> str:
    js = """(()=>{const O=%s;const s=String(getSelection()||'').trim().slice(0,100000);
const m=[...document.querySelectorAll('video,audio')];const v=m.find(e=>!e.paused)||m.find(e=>e.currentTime>0);
const h=/^https?:/.test(location.href);const d={t:document.title};if(h)d.u=location.href;if(s)d.s=s;
if(v){d.m='video';d.at=Math.floor(v.currentTime);const c=v.currentSrc||v.src||'';if(/^https?:/.test(c))d.src=c}
else d.m='page';
if(v&&/(^|\\.)(x|twitter)\\.com$/.test(location.hostname)){const a=v.closest('article');
const l=a&&([...a.querySelectorAll('a[href*="/status/"]')].find(e=>e.querySelector('time'))||a.querySelector('a[href*="/status/"]'));
if(l)d.u=l.href.replace(/\\/(analytics|photo\\/\\d+|video\\/\\d+)$/,'')}
if(!h){if(d.src)d.u=d.src;else if(!s)d.m='upload'}
const w=window.open(O+'/submit#'+encodeURIComponent(JSON.stringify(d)),'_blank');
if(!w)alert('Allow pop-ups for this site to use Summarize.')})()""" % json.dumps(origin)
    return "javascript:" + urllib.parse.quote(re.sub(r"\n", "", js), safe="(){}[]=>,;:'!.|&+/*?-_~")


def bookmarklet_row(origin: str) -> str:
    js = bookmarklet_js(origin)
    return f"""<div class=bmrow><a class=bm href="{html.escape(js)}" title="Drag to your bookmarks bar"
onclick="alert('Drag this to your bookmarks bar, then click it on any page you want summarized.');return false">📝 Summarize</a>
<span class=muted>Bookmarklet: drag it to your bookmarks bar, then click it on any video or page.</span>
<details><summary class=muted>How it works and how to install it</summary><div class=card>
<p>It sends this server, <code>{html.escape(origin)}</code>: the <b>selected text</b> if you've
selected some, otherwise the <b>video or audio that's playing</b> (with its page URL and position),
otherwise the <b>page URL</b>. On X (Twitter) it sends the post the playing video belongs to, so it
works from the timeline too; a link from <i>Copy video address</i> can also be pasted into the form. A new tab shows progress and then links to the Markdown, JSON and PDF.
On a page with no web address the server can open (a local file, for example) it opens an upload page
instead.</p>
<h3>Installing it</h3>
<p><b>Chrome, Edge, Brave:</b> show the bookmarks bar (Ctrl/⌘+Shift+B), then drag the button onto it.</p>
<p><b>Firefox:</b> show the bookmarks toolbar (Ctrl/⌘+Shift+B), then drag the button onto it.</p>
<p><b>Safari (macOS):</b> show the Favorites bar (⌘+Shift+B) and drag the button onto it. If Safari won't
accept the drag: bookmark any page (⌘D) into Favorites, then right-click it → <i>Edit Address</i> and paste
the code below.</p>
<p><b>Safari / Chrome on iPhone or iPad:</b> bookmark any page, edit the bookmark, and replace its address
with the code below.</p>
<p><b>Pop-ups:</b> the bookmarklet opens a new tab; if the browser blocks it, allow pop-ups for that site.</p>
<label>Bookmarklet code <button class="btn secondary" type=button onclick="navigator.clipboard.writeText(document.getElementById('code').textContent);this.textContent='Copied'">Copy</button></label>
<pre id=code>{html.escape(js)}</pre>
<p class=muted>Bookmarklets don't run on the browser's own pages (new tab, settings, the PDF viewer in some
browsers). Limits: videos inside cross-site embeds (e.g. a YouTube player embedded in a blog) aren't
visible to the bookmarklet; open the video on its own page. Pages behind a sign-in can't be fetched by the
server; select the text and use the bookmarklet on the selection instead.</p></div></details></div>"""


async def bookmarklet(request: Request):
    return RedirectResponse("/", status_code=301)       # the bookmarklet now lives on the home page


async def submit(request: Request):
    """Landing page for the bookmarklet: reads the URL fragment and creates the job. With nothing usable
    to send (a local file, a page the server can't take) it becomes an upload page."""
    return page("Summarize", f"""<div id=sending><h1>Submitting…</h1><p class=muted>Sending to the summarizer.</p></div>
<div id=upload style="display:none"><h1>Upload a recording</h1>
<p id=why></p><p id=hint class=muted></p>{upload_zone()}
<p class=muted>Or <a href="/">paste a link or some text</a> instead.</p></div>
<script>
{upload_js()}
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
    job = store.create(inp, CURRENT_USER.get())
    return JSONResponse({"id": job["id"], "url": f"{base_url(request)}/jobs/{job['id']}"}, status_code=201)


def session_of(request: Request) -> str:
    sid = request.cookies.get(SID_COOKIE)
    if sid:
        return "sid:" + hashlib.sha256(sid.encode()).hexdigest()[:24]
    return "bearer"            # API clients without a browser session


class Prechecks:
    """Challenges and tickets live in memory: a restart simply means checking the file again."""

    def __init__(self):
        self.lock = threading.Lock()
        self.challenges: dict[str, dict] = {}
        self.tickets: dict[str, dict] = {}
        self.recent: dict[str, list[float]] = {}

    def prune(self):
        now = time.time()
        for d in (self.challenges, self.tickets):
            for k in [k for k, v in d.items() if v["exp"] < now]:
                d.pop(k, None)

    def allow(self, session: str, per_hour: int = 60) -> bool:
        now = time.time()
        with self.lock:
            hits = [t for t in self.recent.get(session, []) if t > now - 3600]
            if len(hits) >= per_hour:
                return False
            self.recent[session] = hits + [now]
            return True


prechecks = Prechecks()


def sign(payload: dict) -> str:
    body = base64.urlsafe_b64encode(json.dumps(payload, separators=(",", ":")).encode()).decode().rstrip("=")
    return body + "." + hmac.new(SIGNING_KEY, body.encode(), hashlib.sha256).hexdigest()


def unsign(token: str) -> dict:
    body, _, sig = token.partition(".")
    if not hmac.compare_digest(sig, hmac.new(SIGNING_KEY, body.encode(), hashlib.sha256).hexdigest()):
        raise PermissionError("The upload ticket isn't valid. Please choose the file again.")
    return json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))


def audit(event: str, request: Request, **kw):
    """One line per pre-check decision in the service log (journalctl), for review."""
    print(json.dumps({"audit": event, "t": time.strftime("%Y-%m-%dT%H:%M:%S"), "session": session_of(request),
                      "ip": request.client.host if request.client else None, **kw}), file=sys.stderr, flush=True)


def flagged(frame_scores: list[float]) -> bool:
    over = sum(s >= NSFW_THRESHOLD for s in frame_scores)
    return over >= min(NSFW_MIN_FRAMES, len(frame_scores)) and over > 0


async def read_json(request: Request, limit: int) -> dict:
    body = b""
    async for chunk in request.stream():
        body += chunk
        if len(body) > limit:
            raise ValueError("Request too large.")
    return json.loads(body or b"{}")


async def api_precheck(request: Request):
    """Step 1: the browser describes the file; the server picks the frame times to sample."""
    if not PRECHECK:
        return JSONResponse({"precheck": False})
    try:
        d = await read_json(request, 10_000)
        sha, size = str(d.get("sha256", "")).lower(), int(d.get("size") or 0)
        duration = float(d.get("duration") or 0)
        video = bool(d.get("video")) and duration > 0
    except (ValueError, TypeError, json.JSONDecodeError):
        return JSONResponse({"error": "bad request"}, status_code=400)
    if not re.fullmatch(r"[0-9a-f]{64}", sha) or not 0 < size <= MAX_UPLOAD:
        return JSONResponse({"error": f"That file is empty or too big (limit {MAX_UPLOAD / 1048576:,.0f} MB)."},
                            status_code=400)
    if duration > MAX_MINUTES * 60:
        return JSONResponse({"error": f"Too long: {duration / 60:.0f} min (limit {MAX_MINUTES:.0f} min)."},
                            status_code=400)
    session = session_of(request)
    if not prechecks.allow(session):
        audit("rate_limited", request, sha256=sha)
        return JSONResponse({"error": "Too many uploads in the last hour. Please wait and try again."},
                            status_code=429)
    rng = secrets.SystemRandom()
    times = []
    if video:
        n = min(32, max(8, int(duration / 10)))
        lo, hi = min(0.5, duration / 4), max(duration - 0.5, duration * 3 / 4)
        times = sorted(round(rng.uniform(lo, hi), 2) for _ in range(n))
    cid = secrets.token_urlsafe(16)
    with prechecks.lock:
        prechecks.prune()
        prechecks.challenges[cid] = {"sha256": sha, "size": size, "times": times, "video": video,
                                     "session": session, "exp": time.time() + TICKET_SECONDS}
    return JSONResponse({"challenge": cid, "times": times, "width": contentcheck.FRAME_WIDTH})


async def api_precheck_frames(request: Request):
    """Step 2: the browser sends the sampled frames; the server classifies them and issues a ticket."""
    with prechecks.lock:
        ch = prechecks.challenges.pop(request.path_params["cid"], None)
    if not ch or ch["exp"] < time.time() or ch["session"] != session_of(request):
        return JSONResponse({"error": "This check has expired. Please choose the file again."}, status_code=403)
    try:
        d = await read_json(request, 12_000_000)
        frames = [contentcheck.decode_jpeg(base64.b64decode(f)) for f in (d.get("frames") or [])[:64]]
    except Exception:
        return JSONResponse({"error": "Couldn't read the sampled frames."}, status_code=400)
    if frames and len(frames) != len(ch["times"]):
        return JSONResponse({"error": "Wrong number of frames."}, status_code=400)
    sc = await run_in_threadpool(contentcheck.scores, frames, NSFW_MODEL, NSFW_LABELS) if frames else []
    if flagged(sc):
        audit("precheck_rejected", request, sha256=ch["sha256"], size=ch["size"], frames=len(sc),
              over=sum(s >= NSFW_THRESHOLD for s in sc), max=round(max(sc), 3))
        return JSONResponse({"error": "This video appears to contain sexual content, which can't be uploaded "
                                      "here. If that's wrong, the check can be tuned by whoever runs this server.",
                             "rejected": True}, status_code=422)
    nonce = secrets.token_urlsafe(12)
    exp = int(time.time() + TICKET_SECONDS)
    with prechecks.lock:
        prechecks.tickets[nonce] = {"times": ch["times"] if frames else [],
                                    "hashes": [contentcheck.phash(f) for f in frames],
                                    "video": ch["video"], "exp": exp, "used": False}
    audit("ticket_issued", request, sha256=ch["sha256"], size=ch["size"], frames=len(sc),
          max=round(max(sc), 3) if sc else None, browser_decoded=bool(frames))
    return JSONResponse({"ticket": sign({"n": nonce, "h": ch["sha256"], "s": ch["size"], "x": exp,
                                         "a": ch["session"]})})


def take_ticket(request: Request):
    """Check the X-Upload-Ticket header and use it up. None when pre-checks are off."""
    if not PRECHECK:
        return None
    raw = request.headers.get("x-upload-ticket")
    if not raw:
        audit("upload_without_ticket", request)
        raise PermissionError("Uploads have to be checked first: use the upload box on this site.")
    payload = unsign(raw)
    if payload.get("x", 0) < time.time() or payload.get("a") != session_of(request):
        raise PermissionError("The upload check has expired. Please choose the file again.")
    with prechecks.lock:
        rec = prechecks.tickets.get(payload.get("n"))
        if not rec or rec["used"]:
            audit("ticket_reused", request, sha256=payload.get("h"))
            raise PermissionError("That upload check was already used. Please choose the file again.")
        rec["used"] = True
    return {**payload, **rec}


def match_ticket(ticket: dict, got: dict) -> dict:
    """The uploaded bytes must be the file that was checked."""
    if got.get("_sha256") != ticket["h"] or got.get("_size") != ticket["s"]:
        raise ValueError("The uploaded file isn't the one that was checked. Please choose the file again.")
    return {"sha256": ticket["h"], "times": ticket["times"], "hashes": [str(h) for h in ticket["hashes"]],
            "video": ticket["video"]}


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
    digest = hashlib.sha256()
    try:
        with open(part, "wb") as f:
            async for chunk in request.stream():
                size += len(chunk)
                if size > MAX_UPLOAD:
                    raise ValueError(f"That file is too big (limit {MAX_UPLOAD / 1048576:,.0f} MB).")
                digest.update(chunk)
                f.write(chunk)
        if size == 0:
            raise ValueError("The file was empty.")
        meta["_sha256"], meta["_size"] = digest.hexdigest(), size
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
    try:
        ticket = take_ticket(request)
    except PermissionError as e:
        return JSONResponse({"error": str(e)}, status_code=403)
    job = store.create(inp, CURRENT_USER.get(), enqueue=False)
    try:
        stored, _, got = await receive_upload(request, store.dir(job["id"]))
        if ticket:
            inp["precheck"] = match_ticket(ticket, got)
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
    job = own_job(request)
    if not job:
        return JSONResponse({"error": "not found"}, status_code=404)
    if job["status"] != "failed":
        return JSONResponse({"error": "This summary isn't waiting for a file."}, status_code=409)
    try:
        ticket = take_ticket(request)
    except PermissionError as e:
        return JSONResponse({"error": str(e)}, status_code=403)
    d = store.dir(job["id"])
    try:
        stored, original, got = await receive_upload(request, d)
        pre = match_ticket(ticket, got) if ticket else None
    except ValueError as e:
        for f in d.glob("upload.*"):
            f.unlink(missing_ok=True)
        return JSONResponse({"error": str(e)}, status_code=413 if "too big" in str(e) else 400)
    new_input = {**job["input"], "upload": stored, "upload_name": original}
    new_input.pop("precheck", None)
    if pre:
        new_input["precheck"] = pre
    store.requeue(job, input=new_input)
    return JSONResponse({"id": job["id"]}, status_code=202)


async def api_hide(request: Request):
    """Hide a summary (it moves to a collapsed Hidden section at the bottom of the list) or restore it."""
    job = own_job(request)
    if not job:
        return JSONResponse({"error": "not found"}, status_code=404)
    try:
        hidden = bool((await request.json()).get("hidden", True))
    except (ValueError, AttributeError):
        return JSONResponse({"error": "JSON body required"}, status_code=400)
    store.set(job["id"], hidden=hidden)
    return JSONResponse({"id": job["id"], "hidden": hidden})


async def api_retry(request: Request):
    job = own_job(request)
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
    return JSONResponse([{k: j[k] for k in ("id", "title", "status", "created")} | {"hidden": bool(j.get("hidden"))}
                         for j in store.recent(100, CURRENT_USER.get())])


async def api_job(request: Request):
    job = own_job(request)
    if not job:
        return JSONResponse({"error": "not found"}, status_code=404)
    if request.method == "DELETE":
        if job["status"] == "running":
            return JSONResponse({"error": "can't delete a running job"}, status_code=409)
        store.delete(job["id"])
        return JSONResponse({"deleted": job["id"]})
    return JSONResponse(public(job))


def report_body(job: dict) -> str:
    """The body of the job's report.html, for showing in the page itself. Its content is Markdown rendered
    with raw HTML disabled (markdown-it also refuses javascript:, vbscript: and file: links), so it is
    safe to inline; report.html itself is still served with a no-script CSP for "open in new tab"."""
    path = store.dir(job["id"]) / "report.html"
    if not path.is_file():
        return "<p class=bad>The report file is missing.</p>"
    page_html = path.read_text()
    body = page_html[page_html.index("<body>") + 6:page_html.rindex("</body>")]
    return body.replace('src="images/', f'src="/jobs/{job["id"]}/files/images/')


MAILTO_BODY_LIMIT = 6000      # characters; long mailto: links get cut off by some mail apps


def email_text(job: dict, with_pdf: bool = False) -> tuple[str, str]:
    """(subject, plain-text body) for emailing a summary."""
    title = str(job["title"])
    try:
        s = json.loads((store.dir(job["id"]) / "summary.json").read_text())
    except (OSError, json.JSONDecodeError):
        s = {}
    src = job["input"].get("url") or job["input"].get("src")
    lines = [title]
    if src and src.startswith(("http://", "https://")):
        lines.append(f"Source: {src}")
    lines += ["", s.get("summary") or ""]
    if with_pdf:
        lines += ["", "The full summary, with key points, quotes and screenshots, is in the attached PDF."]
    else:
        quotes = [q for q in s.get("quotes") or [] if isinstance(q, dict) and q.get("text")]
        points = [k for k in s.get("key_points") or [] if isinstance(k, dict) and k.get("point")]
        if quotes:
            lines += ["", "Quotes"] + [f"• {'[' + q['time'] + '] ' if q.get('time') else ''}\u201c{q['text']}\u201d"
                                       for q in quotes]
        if points:
            lines += ["", "Key points"] + [f"• {'[' + k['time'] + '] ' if k.get('time') else ''}{k['point']}"
                                           for k in points]
    lines += ["", f"Summarized with Media Summarizer{' (' + s['_model'] + ')' if s.get('_model') else ''}."]
    body = "\n".join(lines).strip()
    if len(body) > MAILTO_BODY_LIMIT:
        body = body[:MAILTO_BODY_LIMIT].rsplit("\n", 1)[0] + "\n\n[…shortened to fit in an email link; download the PDF for the full summary]"
    return title, body


def mailto(subject: str, body: str) -> str:
    q = lambda s: urllib.parse.quote(s, safe="")
    return f"mailto:?subject={q(subject)}&body={q(body.replace(chr(10), chr(13) + chr(10)))}"


def hide_button(job: dict) -> str:
    hidden = bool(job.get("hidden"))
    return (f"<button class=iconbtn type=button data-job='{job['id']}' data-hide='{'0' if hidden else '1'}' "
            f"title='{'Hidden: restore it to the list' if hidden else 'Move to the bottom of the list (hide, keeps it)'}' "
            f"aria-label='{'Restore' if hidden else 'Hide'}'>{ICONS['restore' if hidden else 'hide']}</button>")


def share_menu(job: dict) -> str:
    plain = mailto(*email_text(job))
    out = (f"<details class=menu><summary class=iconbtn title='Send this summary by email'>{ICONS['share']}Share ▾"
           f"</summary><div class=list><a href='{html.escape(plain)}'>Email summary (as text)</a>")
    if "summary.pdf" in job["files"]:
        withpdf = mailto(*email_text(job, with_pdf=True))
        out += (f"<a href='{html.escape(withpdf)}' id=mailpdf "
                f"data-pdf='/jobs/{job['id']}/files/summary.pdf?download=1'>Email with PDF…</a>")
    return out + "</div></details>"


SHARE_JS = """
(() => {
  const a = document.getElementById('mailpdf'); if (!a) return;
  a.onclick = (e) => {
    e.preventDefault();
    const dl = document.createElement('a'); dl.href = a.dataset.pdf; dl.download = ''; document.body.append(dl); dl.click(); dl.remove();
    const note = document.getElementById('notice') || Object.assign(document.createElement('div'), {id: 'notice'});
    note.textContent = 'The PDF is downloading. Your email app is opening a draft: drag the PDF from your Downloads into it. (Email links can\u2019t attach files themselves.)';
    document.body.append(note); setTimeout(() => note.remove(), 15000);
    a.closest('details').open = false;
    setTimeout(() => { location.href = a.href; }, 700);
  };
})();
"""


def download_buttons(job: dict) -> str:
    base = f"/jobs/{job['id']}/files/"
    have = set(job["files"])
    out = [f"<a class=iconbtn href='{base}{f}?download=1' title='Download {label}'>{ICONS['download']}{label}</a>"
           for f, label in (("summary.md", "Markdown"), ("summary.pdf", "PDF"), ("summary.json", "JSON"))
           if f in have]
    extra = [(f, label) for f, label in (("transcript.txt", "Transcript (text)"), ("transcript.srt", "Subtitles (SRT)"),
                                         ("transcript.json", "Transcript (JSON)"), ("source.txt", "Source text"))
             if f in have]
    if extra:
        out.append(f"<details class=menu><summary class=iconbtn title='Transcript downloads'>{ICONS['text']}"
                   "Transcript ▾</summary><div class=list>"
                   + "".join(f"<a href='{base}{f}?download=1'>{label}</a>" for f, label in extra) + "</div></details>")
    if "report.html" in have:
        out.append(f"<a class=iconbtn href='{base}report.html' target=_blank title='Open the report on its own'>"
                   f"{ICONS['open']}</a>")
    out.append(share_menu(job))
    out.append(hide_button(job))
    out.append(f"<button class='iconbtn danger' type=button id=del title='Delete this summary'>{ICONS['trash']}</button>")
    if job.get("elapsed"):
        out.insert(0, f"<span class=muted title='Time to produce this summary'>{job['elapsed']} s</span>")
    return "".join(out)


async def job_page(request: Request):
    job = own_job(request)
    if not job:
        return app_page("Not found", "<h1>Not found</h1><p>That summary may have been deleted.</p>", code=404)
    jid = job["id"]
    inp = job["input"]
    src = inp.get("url")
    src_html = (f"<a href='{html.escape(src)}' rel=noreferrer target=_blank>{html.escape(src[:100])}</a>"
                if src else f"Uploaded file: {html.escape(inp['upload_name'])}" if inp.get("upload_name")
                else "Selected text")
    if src and inp.get("upload_name"):
        src_html += f" · uploaded file: {html.escape(inp['upload_name'])}"
    at = f" · watching at {fmt(inp['at'])}" if inp.get("at") else ""
    crumb = "<a class=crumb href='/'>← All summaries</a>"
    if job["status"] == "done":
        return app_page(job["title"], f"<article class=report>{report_body(job)}</article>"
                        "<script>document.getElementById('del').onclick = async () => {"
                        "if (!confirm('Delete this summary and its files?')) return;"
                        f"const r = await fetch('/api/jobs/{jid}', {{method: 'DELETE'}}); if (r.ok) location.href = '/';}};"
                        f"{SHARE_JS}</script>", current=jid, status="done", top_left=crumb, top_right=download_buttons(job))
    return app_page(job["title"], f"""<div class=page><div id=head><h1 id=title>{html.escape(str(job['title']))}</h1><p class=muted>{src_html}{at}</p></div>
<div class=card id=status><b id=stage>{html.escape(job['stage'])}</b> <span id=detail class=muted></span>
<progress id=prog max=1 value="{job['progress']}"></progress><p id=err class=bad></p>
<button class="btn secondary" type=button id=again style="display:none">Try again</button>
<details id=tech style="display:none"><summary class=muted>Technical details</summary><pre id=techtext></pre></details></div>
{fallback_panel(job)}
<p><button class="btn secondary" id=del style="display:none">Delete this summary</button></p>
<script>
const id = {json.dumps(jid)};
let fallbackReady = false;
{upload_js()}
async function poll() {{
  const r = await fetch('/api/jobs/' + id); if (!r.ok) return;
  const j = await r.json();
  document.getElementById('title').textContent = j.title;
  document.getElementById('favicon').href = '/icons/' + j.status + '.png';
  const cur = document.querySelector('#jobs [data-id="' + id + '"]');
  if (cur) {{ cur.querySelector('.s').textContent = {json.dumps(STATUS_ICON)}[j.status] || ''; cur.querySelector('.t').textContent = j.title; }}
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
    if (![...{json.dumps(list(FALLBACK_KINDS))}, ...{json.dumps(list(NO_RETRY_KINDS))}].includes(j.error_kind)) {{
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
    location.reload();                 // the server renders the finished report in place
    return;
  }}
  if (j.status === 'uploading') document.getElementById('stage').textContent = 'Waiting for the upload…';
  if (j.status !== 'failed') setTimeout(poll, 2000);
}}
const del = async () => {{
  if (!confirm('Delete this summary and its files?')) return;
  const r = await fetch('/api/jobs/' + id, {{method: 'DELETE'}}); if (r.ok) location.href = '/';
}};
document.getElementById('del').onclick = del;
poll();
</script></div>""", current=jid, status=job["status"], top_left=crumb, top_right=hide_button(job))


CONTENT_TYPES = {".md": "text/markdown; charset=utf-8", ".json": "application/json", ".pdf": "application/pdf",
                 ".srt": "text/plain; charset=utf-8", ".txt": "text/plain; charset=utf-8",
                 ".html": "text/html; charset=utf-8", ".jpg": "image/jpeg"}


async def job_file(request: Request):
    job = own_job(request)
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
    return JSONResponse({"ok": not SETUP_PROBLEM, "queued": store.queue.qsize(),
                         **({"setup_needed": SETUP_PROBLEM} if SETUP_PROBLEM else {})})


app = Starlette(
    routes=[
        Route("/", home),
        Route("/signin", signin, methods=["GET", "POST"]),
        Route("/signout", signout, methods=["POST"]),
        Route("/login", lambda r: RedirectResponse("/", status_code=303)),
        Route("/bookmarklet", bookmarklet),
        Route("/submit", submit),
        Route("/healthz", healthz),
        Route("/icons/{status}.png", icon),
        Route("/api/jobs", api_create, methods=["POST"]),
        Route("/api/jobs", api_list, methods=["GET"]),
        Route("/api/upload", api_upload, methods=["POST"]),
        Route("/api/precheck", api_precheck, methods=["POST"]),
        Route("/api/precheck/{cid}/frames", api_precheck_frames, methods=["POST"]),
        Mount("/static", StaticFiles(directory=HERE / "static"), name="static"),
        Route("/api/jobs/{id}", api_job, methods=["GET", "DELETE"]),
        Route("/api/jobs/{id}/upload", api_job_upload, methods=["POST"]),
        Route("/api/jobs/{id}/retry", api_retry, methods=["POST"]),
        Route("/api/jobs/{id}/hide", api_hide, methods=["POST"]),
        Route("/jobs/{id}", job_page),
        Route("/jobs/{id}/files/{path:path}", job_file),
    ],
    middleware=[Middleware(Guard)],
)


def rerender(job_id: str) -> str:
    """Rebuild a finished summary's Markdown, HTML report and PDF from its saved files (summary.json,
    transcript or source text, screenshots), without downloading or asking the model again."""
    job = store.jobs.get(job_id)
    if not job or job["status"] != "done":
        return "skipped (not a finished summary)"
    d = store.dir(job_id)
    summary = json.loads((d / "summary.json").read_text())
    source_meta = dict(summary.get("_source") or {})
    if (d / "transcript.json").is_file():
        full_text = summarize.timestamped(json.loads((d / "transcript.json").read_text()))
        heading, label = "Transcript", "Full timestamped transcript"
        extra = [f for f in ("transcript.json", "transcript.srt", "transcript.txt") if (d / f).is_file()]
    elif (d / "source.txt").is_file():
        full_text, heading, label, extra = (d / "source.txt").read_text(), "Source text", "Full text", ["source.txt"]
    else:
        return "skipped (no transcript or source text)"
    images = {}
    for f in sorted((d / "images").glob("*.jpg")) if (d / "images").is_dir() else []:
        key = "cover" if f.name.startswith("00-cover") else int(f.name.split("-")[0]) - 1
        images[key] = f"images/{f.name}"
    write_reports(job, summary, source_meta, images, full_text, heading, label, extra)
    store.update(job, stage="Done", progress=1.0)
    return "re-rendered: " + ", ".join(job["files"])


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--rerender":
        # Maintenance: python service.py --rerender all|JOB_ID...  (then restart the service)
        store.load()
        ids = [j["id"] for j in store.recent(100_000)] if sys.argv[2:] == ["all"] else sys.argv[2:]
        for job_id in ids:
            try:
                print(job_id, rerender(job_id))
            except Exception as e:
                print(job_id, "failed:", e)
        return
    if SETUP_PROBLEM:
        print(f"Setup needed: {SETUP_PROBLEM} Until it's fixed, every page shows a setup page.",
              file=sys.stderr)
    store.load()
    users.load()
    threading.Thread(target=worker, daemon=True).start()
    threading.Thread(target=janitor, daemon=True).start()
    print(f"Media Summarizer on http://{HOST}:{PORT}/  (data: {DATA}, LLM: {LLM_MODEL} at {API_BASE})",
          file=sys.stderr)
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")


if __name__ == "__main__":
    main()
