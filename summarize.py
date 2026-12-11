"""Summarize a transcript from transcribe.py with a local LLM, and illustrate it with video frames.

    # Ollama on another machine, reached through an SSH tunnel that this script opens and closes:
    python3 summarize.py transcripts/talk.json --video talk.mp4 --ssh gpu-box

    # Any OpenAI-compatible endpoint (Ollama, llama.cpp server, vLLM, LM Studio):
    python3 summarize.py transcripts/talk.json --api-base http://localhost:11434/v1 --model qwen3.8:27b

Writes a Markdown report (default: next to the video, or next to the transcript) with a summary,
timestamped key points, decisions, action items and, with --video, screenshots of key moments
embedded as base64 JPEGs so the file is self-contained. GitHub strips base64 images when it renders
Markdown, so for a file that will be viewed there, pass --image-dir to write the screenshots as JPEG
files next to the report and link them by relative path instead. The model's structured answer is saved as
NAME.summary.json; pass --from-json to re-render the report without calling the model again.

Only the standard library is needed; numpy (used to pick the sharpest frame) is optional.
"""

import argparse
import base64
import json
import os
import pathlib
import re
import socket
import subprocess
import sys
import time
import urllib.request

PROMPT = """You are given a timestamped transcript of a recording. It was produced by automatic \
speech recognition, so expect mis-heard words, especially names and technical terms.{context}{glossary}

Reply with one JSON object only, no prose around it, with these keys:
- "title": a short descriptive title for the recording.
- "kind": "talk", "meeting", "demo", "interview" or "other".
- "participants": names of people speaking or mentioned as present (empty list if unknown).
- "summary": one paragraph (4-8 sentences) on what the recording is about and what came out of it.
- "key_points": 6-12 objects {{"time": "mm:ss", "point": "..."}} in the order they come up; \
each point one or two sentences.
- "decisions": list of strings, things agreed or decided (empty list if none).
- "action_items": list of {{"owner": "name or null", "item": "..."}} (empty list if none).
- "open_questions": list of strings, unresolved issues or concerns raised (empty list if none).
- "key_moments": {moments} objects {{"time": "mm:ss", "title": "...", "description": "..."}} \
for the moments most worth a screenshot: something being shown or demonstrated, or a turning \
point in the discussion. Prefer moments when something is on screen being described.
- "quotes": 3-6 objects {{"time": "mm:ss", "text": "..."}}, short verbatim quotes.
- "headline_quote": the single most striking or memorable of those quotes, copied exactly.

Use timestamps from the transcript. Correct obvious speech-recognition errors in your own \
wording (not inside quotes). Stick to what the transcript says.

Transcript:
"""

DOC_PROMPT = """You are given the text of a {what}.{context}{glossary}

Reply with one JSON object only, no prose around it, with these keys:
- "title": a short descriptive title.
- "kind": "article", "documentation", "discussion", "paper", "notes" or "other".
- "participants": authors or people central to the text (empty list if none).
- "summary": one paragraph (4-8 sentences) on what the text says and why it matters.
- "key_points": 5-10 objects {{"point": "..."}} in the order they appear; each one or two sentences.
- "decisions": list of strings, conclusions or recommendations the text makes (empty list if none).
- "action_items": list of {{"owner": "name or null", "item": "..."}}, concrete next steps it \
suggests (empty list if none).
- "open_questions": list of strings, open issues, caveats or claims that need checking (empty list if none).
- "quotes": 2-5 objects {{"text": "..."}}, short verbatim quotes.

Stick to what the text says.

Text:
"""


def _extras(context, glossary) -> dict:
    return {"context": f"\n\nContext: {context}" if context else "",
            "glossary": f"\n\nCorrect spellings of names and terms that may appear: {glossary}"
            if glossary else ""}


def transcript_prompt(lines: str, context=None, glossary=None, moments: int = 8) -> str:
    return PROMPT.format(**_extras(context, glossary), moments=moments) + lines


def document_prompt(text: str, what: str = "web page", context=None, glossary=None) -> str:
    return DOC_PROMPT.format(**_extras(context, glossary), what=what) + text


def fmt_time(t: float) -> str:
    t = int(t)
    return f"{t // 3600}:{t // 60 % 60:02}:{t % 60:02}" if t >= 3600 else f"{t // 60:02}:{t % 60:02}"


def parse_time(s) -> float:
    parts = [float(p) for p in str(s).strip().strip("[]").split(":")]
    secs = 0.0
    for p in parts:
        secs = secs * 60 + p
    return secs


def sentences(words: list[dict], max_words: int = 40) -> list[tuple[float, str]]:
    """Group word timestamps into (start, sentence) lines."""
    out, cur = [], []
    for w in words:
        cur.append(w)
        if re.search(r"[.!?。？！]$", w["text"]) or len(cur) >= max_words:
            out.append((cur[0]["start"], " ".join(x["text"] for x in cur)))
            cur = []
    if cur:
        out.append((cur[0]["start"], " ".join(x["text"] for x in cur)))
    return out


def timestamped(transcript: dict) -> str:
    if transcript.get("words"):
        return "\n".join(f"[{fmt_time(t)}] {s}" for t, s in sentences(transcript["words"]))
    return "\n".join(f"[{fmt_time(s['start'])}] {s['text']}" for s in transcript["segments"])


# --------------------------------------------------------------------------- model

class Tunnel:
    """ssh -L to a remote Ollama (or other server) for the lifetime of a with-block."""

    def __init__(self, host: str, remote_port: int, local_port: int):
        self.host, self.remote_port, self.local_port = host, remote_port, local_port

    def __enter__(self):
        self.proc = subprocess.Popen(
            ["ssh", "-N", "-o", "ExitOnForwardFailure=yes", "-o", "BatchMode=yes",
             "-L", f"{self.local_port}:localhost:{self.remote_port}", self.host])
        for _ in range(100):
            if self.proc.poll() is not None:
                raise SystemExit(f"ssh tunnel to {self.host} failed (is port {self.local_port} free?)")
            with socket.socket() as s:
                if s.connect_ex(("127.0.0.1", self.local_port)) == 0:
                    return self
            time.sleep(0.1)
        raise SystemExit(f"timed out opening ssh tunnel to {self.host}")

    def __exit__(self, *exc):
        self.proc.terminate()
        self.proc.wait()


def chat(api_base: str, model: str, prompt: str, effort: str | None, api_key: str | None) -> str:
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2, "response_format": {"type": "json_object"}}
    if effort:
        body["reasoning_effort"] = effort
    req = urllib.request.Request(
        api_base.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json",
                 **({"Authorization": f"Bearer {api_key}"} if api_key else {})})
    with urllib.request.urlopen(req, timeout=3600) as r:
        resp = json.load(r)
    usage = resp.get("usage") or {}
    print(f"  {usage.get('prompt_tokens', '?')} prompt tokens, "
          f"{usage.get('completion_tokens', '?')} completion tokens", file=sys.stderr)
    return resp["choices"][0]["message"]["content"]


def parse_json(text: str) -> dict:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < 0:
        raise ValueError("no JSON object in the model's reply")
    return json.loads(text[start:end + 1])


def ask_model(prompt: str, api_base: str, model: str, effort=None, api_key=None, retries: int = 1) -> dict:
    """Call the model and parse its JSON answer, retrying once on an unparseable reply."""
    for attempt in range(retries + 1):
        reply = chat(api_base, model, prompt, effort, api_key)
        try:
            summary = parse_json(reply)
            summary["_model"] = model
            return summary
        except (ValueError, json.JSONDecodeError) as e:
            if attempt == retries:
                raise ValueError(f"could not parse the model's reply ({e}): {reply[:500]}")
            prompt += "\n\nYour previous reply was not valid JSON. Reply with one JSON object only."


# --------------------------------------------------------------------------- frames

def grab(video: pathlib.Path, t: float, width: int, quality: int = 4) -> bytes:
    return subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-ss", f"{t:.2f}", "-i", str(video),
         "-frames:v", "1", "-vf", f"scale={width}:-2", "-q:v", str(quality), "-f", "mjpeg", "pipe:1"],
        check=True, capture_output=True).stdout


def sharpness(video: pathlib.Path, t: float) -> float:
    """Variance of the Laplacian of a small grayscale frame (higher = sharper)."""
    import numpy as np
    w, h = 320, 180
    raw = subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-ss", f"{t:.2f}", "-i", str(video), "-frames:v", "1",
         "-vf", f"scale={w}:{h},format=gray", "-f", "rawvideo", "pipe:1"],
        capture_output=True).stdout
    if len(raw) != w * h:
        return -1.0
    a = np.frombuffer(raw, dtype=np.uint8).reshape(h, w).astype(np.float32)
    lap = a[1:-1, :-2] + a[1:-1, 2:] + a[:-2, 1:-1] + a[2:, 1:-1] - 4 * a[1:-1, 1:-1]
    return float(lap.var())


def best_frame_time(video: pathlib.Path, t: float, duration: float) -> float:
    """Pick the sharpest frame from t-1 s to t+5 s (handheld recordings blur when moving)."""
    try:
        import numpy  # noqa: F401
    except ImportError:
        return t
    candidates = [min(max(0.0, t + d), max(0.0, duration - 0.5)) for d in (-1, 0, 1, 2, 3, 4, 5)]
    return max(candidates, key=lambda c: sharpness(video, c))


SAME_PICTURE = 0.9     # edge correlation above which two screenshots count as the same picture


def _edge_signature(jpeg: bytes):
    """Unit-length edge map of a small greyscale copy: compares layout and text, ignores colour
    shifts, slow pans and animated details. Measured: a podcast's static card scores >= 0.94
    against itself across the episode; different slides from one talk score <= 0.77."""
    import io
    import numpy as np
    from PIL import Image, ImageFilter
    im = Image.open(io.BytesIO(jpeg)).convert("L")
    im = im.resize((128, max(1, round(im.height * 128 / im.width)))).filter(ImageFilter.FIND_EDGES)
    a = np.asarray(im, dtype=float)
    return a / (np.linalg.norm(a) + 1e-9)


def drop_repeats(jpegs: dict) -> dict:
    """Keep a screenshot only if it looks different from every one kept before it, so a podcast
    with a still image gets one picture rather than the same one at every key moment."""
    try:
        kept, sigs = {}, []
        for i, jpeg in jpegs.items():
            sig = _edge_signature(jpeg)
            if all(sig.shape != s.shape or float((sig * s).sum()) < SAME_PICTURE for s in sigs):
                kept[i] = jpeg
                sigs.append(sig)
        if len(kept) < len(jpegs):
            print(f"  {len(jpegs) - len(kept)} of {len(jpegs)} screenshots dropped as repeats", file=sys.stderr)
        return kept
    except ImportError:        # Pillow not installed: keep them all
        return jpegs


def _interest(jpeg: bytes) -> float:
    """Rough visual punch: colourfulness (Hasler & Suesstrunk) plus contrast."""
    import io
    import numpy as np
    from PIL import Image
    a = np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB").resize((160, 90)), dtype=float)
    rg, yb = a[..., 0] - a[..., 1], (a[..., 0] + a[..., 1]) / 2 - a[..., 2]
    colour = np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean())
    return float(colour + 0.5 * a.mean(axis=2).std())


def cover_jpeg(video, summary: dict, duration: float, width: int, grabbed: dict):
    """The cover picture: the frame at the headline quote (the model's pick of the most striking
    quote), else at the first quote with a time, else the most colourful key-moment screenshot."""
    quotes = [q for q in normalize(dict(summary)).get("quotes", []) if q.get("time")]
    head = str(summary.get("headline_quote") or "").strip().strip('"“”').lower()
    q = next((q for q in quotes if head and (head in q["text"].lower() or q["text"].lower() in head)),
             quotes[0] if quotes else None)
    if q:
        try:
            jpeg = grab(video, best_frame_time(video, parse_time(q["time"]), duration), width)
            if jpeg:
                print(f"  cover: frame at quote {q['time']}", file=sys.stderr)
                return jpeg
        except (subprocess.CalledProcessError, ValueError):
            pass
    try:
        return max(grabbed.values(), key=_interest) if grabbed else None
    except ImportError:
        return next(iter(grabbed.values()), None)


def screenshots(video: pathlib.Path, summary: dict, duration: float, width: int = 1024,
                image_dir=None, out_dir: pathlib.Path = pathlib.Path(".")) -> dict:
    """Grab the sharpest frame near each key moment. Returns {moment index: image URL}:
    base64 data URLs, or (with image_dir) paths relative to out_dir of JPEG files written there.
    Screenshots that repeat an earlier one (e.g. a podcast's still image) are left out."""
    grabbed = {}
    moments = summary.get("key_moments", [])
    for i, m in enumerate(moments):
        try:
            t = best_frame_time(video, parse_time(m["time"]), duration)
            jpeg = grab(video, t, width)
            if not jpeg:
                raise ValueError("no frame")
            grabbed[i] = jpeg
            print(f"  screenshot {i + 1}: {m['time']} -> {fmt_time(t)}", file=sys.stderr)
        except (subprocess.CalledProcessError, ValueError, KeyError) as e:
            print(f"  skipped screenshot for {m.get('time')}: {e}", file=sys.stderr)
    cover = cover_jpeg(video, summary, duration, width, grabbed)
    if cover:
        grabbed = {"cover": cover, **grabbed}     # first, so repeats of it are dropped from the moments
    images = {}
    for i, jpeg in drop_repeats(grabbed).items():
        if i == "cover":
            name = "00-cover.jpg"
            if image_dir:
                (out_dir / image_dir).mkdir(parents=True, exist_ok=True)
                (out_dir / image_dir / name).write_bytes(jpeg)
                images[i] = f"{pathlib.PurePosixPath(image_dir) / name}".replace(" ", "%20")
            else:
                images[i] = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()
            continue
        if image_dir:
            name = f"{i + 1:02}-{fmt_time(parse_time(moments[i]['time'])).replace(':', '-')}.jpg"
            (out_dir / image_dir).mkdir(parents=True, exist_ok=True)
            (out_dir / image_dir / name).write_bytes(jpeg)
            images[i] = f"{pathlib.PurePosixPath(image_dir) / name}".replace(" ", "%20")
        else:
            images[i] = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()
    return images


# --------------------------------------------------------------------------- report

def normalize(s: dict) -> dict:
    """Coerce the model's answer to the expected shapes: models sometimes return plain strings where
    objects were asked for (or the reverse), or a single value where a list was asked for."""
    def as_list(v):
        return v if isinstance(v, list) else ([] if v in (None, "") else [v])

    def objs(v, key):
        out = []
        for x in as_list(v):
            if isinstance(x, dict):
                if x.get(key) is None:
                    x = {**x, key: next((str(y) for y in x.values() if isinstance(y, str) and y), "")}
                out.append(x)
            elif x not in (None, ""):
                out.append({key: str(x)})
        return out

    def strs(v):
        return [x if isinstance(x, str) else
                next((str(y) for y in x.values() if isinstance(y, str)), str(x)) if isinstance(x, dict) else str(x)
                for x in as_list(v) if x not in (None, "")]

    s = dict(s)
    for field, key in (("key_points", "point"), ("action_items", "item"), ("quotes", "text"),
                       ("key_moments", "title")):
        s[field] = objs(s.get(field), key)
    for field in ("decisions", "open_questions", "participants"):
        s[field] = strs(s.get(field))
    for field in ("title", "summary"):
        if s.get(field) is not None and not isinstance(s[field], str):
            s[field] = str(s[field])
    return s


def _at(item: dict) -> str:
    return f"**[{item['time']}]** " if item.get("time") else ""


def render(s: dict, transcript: dict, images: dict, include_transcript: bool, lines: str,
           heading: str = "Transcript", label: str = "Full timestamped transcript") -> str:
    s = normalize(s)
    md = [f"# {s.get('title') or transcript.get('title') or 'Summary'}", ""]
    meta = [f"**Source:** `{transcript.get('source')}`"]
    if transcript.get("duration"):
        meta.append(f"**Length:** {fmt_time(transcript['duration'])}")
    if s.get("participants"):
        meta.append(f"**Participants:** {', '.join(s['participants'])}")
    meta.append((f"**Transcribed by:** {transcript['model']} · " if transcript.get("model") else "")
                + f"**Summarized by:** {s.get('_model')}")
    summary = s.get("summary", "")
    if images.get("cover"):       # floated beside the first paragraph, like a drop cap
        summary = f"![Cover]({images['cover']}) {summary}"
    md += ["  \n".join(meta), "", "## Summary", "", summary, ""]

    if s.get("quotes"):
        md += ["## Quotes", ""] + [f"> {_at(q)}“{q['text']}”" + "\n" for q in s["quotes"]]
    if s.get("key_points"):
        md += ["## Key points", ""] + [f"- {_at(p)}{p['point']}" for p in s["key_points"]] + [""]
    if s.get("decisions"):
        md += ["## Decisions", ""] + [f"- {d}" for d in s["decisions"]] + [""]
    if s.get("action_items"):
        md += ["## Action items", ""] + [
            f"- [ ] {('**' + a['owner'] + ':** ') if a.get('owner') else ''}{a['item']}"
            for a in s["action_items"]] + [""]
    if s.get("open_questions"):
        md += ["## Open questions", ""] + [f"- {q}" for q in s["open_questions"]] + [""]
    if s.get("key_moments"):
        md += ["## Key moments", ""]
        for i, m in enumerate(s["key_moments"]):
            md += [f"### [{m['time']}] {m['title']}", "", m.get("description", ""), ""]
            if i in images:
                md += [f"![{m['title']}]({images[i]})", ""]
    if include_transcript:
        md += [f"## {heading}", "", f"<details><summary>{label}</summary>", "",
               lines.replace("\n", "  \n"), "", "</details>", ""]
    return "\n".join(md)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("transcript", help="NAME.json written by transcribe.py")
    p.add_argument("--video", help="video file to take key-moment screenshots from")
    p.add_argument("-o", "--output", help="Markdown file to write (default: next to the video or transcript)")
    p.add_argument("--model", default=os.environ.get("SUMMARY_MODEL", "qwen3.8:27b"))
    p.add_argument("--api-base", default=os.environ.get("SUMMARY_API_BASE", "http://localhost:11434/v1"),
                   help="OpenAI-compatible base URL (default: Ollama on localhost)")
    p.add_argument("--api-key-env", default="SUMMARY_API_KEY", help="env var holding an API key, if needed")
    p.add_argument("--ssh", metavar="HOST",
                   help="reach the model server on HOST through an ssh tunnel (port from --api-base)")
    p.add_argument("--effort", default="medium", help="reasoning effort for thinking models ('' to omit)")
    p.add_argument("--context", help="what the recording is, e.g. 'internal product meeting about X'")
    p.add_argument("--glossary", help="comma-separated names/terms the speech recognizer may have mis-heard")
    p.add_argument("--moments", type=int, default=8, help="number of key moments to illustrate (default: 8)")
    p.add_argument("--width", type=int, default=1024, help="screenshot width in pixels (default: 1024)")
    p.add_argument("--image-dir", metavar="DIR",
                   help="write screenshots as JPEG files in DIR (relative to the report) and link them, "
                        "instead of embedding base64; needed for GitHub, which strips base64 images")
    p.add_argument("--no-transcript", action="store_true", help="don't append the full transcript")
    p.add_argument("--from-json", action="store_true",
                   help="re-render from the saved NAME.summary.json instead of calling the model")
    args = p.parse_args()

    tpath = pathlib.Path(args.transcript)
    transcript = json.loads(tpath.read_text())
    video = pathlib.Path(args.video) if args.video else None
    base = video if video else tpath
    out = pathlib.Path(args.output) if args.output else base.with_suffix(".md")
    saved = out.with_suffix(".summary.json")
    lines = timestamped(transcript)

    if args.from_json:
        summary = json.loads(saved.read_text())
    else:
        prompt = transcript_prompt(lines, args.context, args.glossary, args.moments)
        api_base = args.api_base
        tunnel = None
        if args.ssh:
            m = re.match(r"^(https?://)[^/:]+(?::(\d+))?(.*)$", api_base)
            remote_port = int(m.group(2) or 80)
            local_port = remote_port + 1
            api_base = f"{m.group(1)}localhost:{local_port}{m.group(3)}"
            tunnel = Tunnel(args.ssh, remote_port, local_port)
        print(f"Asking {args.model} at {args.ssh or api_base} "
              f"({len(prompt) // 4} tokens approx.)...", file=sys.stderr)
        started = time.perf_counter()
        if tunnel:
            with tunnel:
                reply = chat(api_base, args.model, prompt, args.effort or None, os.environ.get(args.api_key_env))
        else:
            reply = chat(api_base, args.model, prompt, args.effort or None, os.environ.get(args.api_key_env))
        print(f"  answered in {time.perf_counter() - started:.0f}s", file=sys.stderr)
        try:
            summary = parse_json(reply)
        except (ValueError, json.JSONDecodeError) as e:
            raw = out.with_suffix(".reply.txt")
            raw.write_text(reply)
            raise SystemExit(f"Could not parse the model's reply ({e}); saved it to {raw}")
        summary["_model"] = args.model
        saved.write_text(json.dumps(summary, ensure_ascii=False, indent=1))

    images = {}
    if video:
        images = screenshots(video, summary, transcript.get("duration") or 0, args.width,
                             args.image_dir, out.parent)

    out.write_text(render(summary, transcript, images, not args.no_transcript, lines))
    print(f"Wrote {out} ({out.stat().st_size / 1e6:.1f} MB)", file=sys.stderr)


if __name__ == "__main__":
    main()
