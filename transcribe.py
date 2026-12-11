"""Command-line transcription of a local file or a URL (YouTube etc.) with Cohere Transcribe 2.

    .venv/bin/python transcribe.py https://youtu.be/VIDEO_ID
    .venv/bin/python transcribe.py talk.mp4 --model full --language en -o out/

URLs are downloaded with yt-dlp (audio only). Long recordings are split into windows of
about --window seconds, cut at the quietest point near each boundary, so memory use stays
flat and progress is reported as it goes. Writes NAME.txt, NAME.srt and NAME.json.
"""

import argparse
import json
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

import server
from server import LANGUAGES, MODELS, SAMPLE_RATE


def is_url(s: str) -> bool:
    return re.match(r"^https?://", s) is not None


def download(url: str, dest: pathlib.Path) -> tuple[pathlib.Path, dict]:
    """Download the best audio stream with yt-dlp; return its path and metadata."""
    ytdlp = shutil.which("yt-dlp")
    cmd = [ytdlp] if ytdlp else [sys.executable, "-m", "yt_dlp"]
    info = json.loads(subprocess.run(
        cmd + ["--no-playlist", "--dump-single-json", url],
        check=True, capture_output=True, text=True,
    ).stdout)
    subprocess.run(
        cmd + ["--no-playlist", "-f", "bestaudio/best", "-o", str(dest / "audio.%(ext)s"), url],
        check=True,
    )
    path = next(p for p in dest.iterdir() if p.name.startswith("audio."))
    meta = {k: info.get(k) for k in ("id", "title", "uploader", "upload_date", "duration", "webpage_url")}
    return path, meta


def decode_file(path: pathlib.Path) -> np.ndarray:
    """Decode a file on disk to 16 kHz mono float32 (avoids reading it all into a pipe)."""
    proc = subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(path), "-map", "0:a:0",
         "-f", "f32le", "-ac", "1", "-ar", str(SAMPLE_RATE), "pipe:1"],
        capture_output=True,
    )
    if proc.returncode != 0:
        raise SystemExit(f"ffmpeg failed: {proc.stderr.decode(errors='replace').strip()}")
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def split_points(audio: np.ndarray, window: float, search: float = 5.0) -> list[int]:
    """Sample indices to cut at: near every `window` seconds, at the quietest 100 ms."""
    hop = SAMPLE_RATE // 10
    cuts, pos, n = [0], 0, len(audio)
    while n - pos > window * SAMPLE_RATE * 1.25:
        target = pos + int(window * SAMPLE_RATE)
        lo, hi = target - int(search * SAMPLE_RATE), target + int(search * SAMPLE_RATE)
        frames = audio[lo:hi][: (hi - lo) // hop * hop].reshape(-1, hop)
        quietest = int(np.argmin((frames * frames).mean(axis=1)))
        pos = lo + quietest * hop + hop // 2
        cuts.append(pos)
    cuts.append(n)
    return cuts


def srt_time(t: float) -> str:
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def to_srt(words: list[dict], max_words: int = 14, max_gap: float = 1.0) -> str:
    """Group words into captions, breaking on sentence ends, pauses and length."""
    cues, cur = [], []
    for w in words:
        if cur and (len(cur) >= max_words or w["start"] - cur[-1]["end"] > max_gap):
            cues.append(cur)
            cur = []
        cur.append(w)
        if re.search(r"[.!?。？！]$", w["text"]):
            cues.append(cur)
            cur = []
    if cur:
        cues.append(cur)
    out = []
    for i, cue in enumerate(cues, 1):
        out.append(f"{i}\n{srt_time(cue[0]['start'])} --> {srt_time(cue[-1]['end'])}\n"
                   f"{server.join_words(cue)}\n")
    return "\n".join(out)


def paragraphs(segments: list[dict]) -> str:
    """Plain text, one paragraph per window, wrapped by sentence for readability."""
    return "\n\n".join(s["text"].strip() for s in segments if s["text"].strip()) + "\n"


def ensure_model(model_key: str):
    """Load a model once per process (no-op if it is already loaded)."""
    if server.state["status"].get(model_key) == "ready":
        return
    if model_key not in server.enabled_models:
        server.enabled_models.append(model_key)
    server.load_model(model_key)
    if server.state["status"][model_key] != "ready":
        raise RuntimeError(server.state["status"][model_key])


def transcribe_audio(audio: np.ndarray, model_key: str, language=None, mode: str = "clean",
                     window: float = 120.0, progress=None) -> tuple[list, list, float]:
    """Transcribe 16 kHz mono audio window by window. Returns (segments, words, seconds taken).

    progress(i, n, seconds_done, x_realtime) is called after each window.
    """
    cuts = split_points(audio, window)
    segments, words, started = [], [], time.perf_counter()
    for i, (a, b) in enumerate(zip(cuts, cuts[1:]), 1):
        r = server.transcribe(audio[a:b], language, mode, True, model_key)
        offset = a / SAMPLE_RATE
        words += [{"text": w["text"], "start": round(w["start"] + offset, 3),
                   "end": round(w["end"] + offset, 3)} for w in r["words"]]
        segments.append({"start": round(offset, 3), "end": round(b / SAMPLE_RATE, 3),
                         "text": r["text"], "elapsed": round(r["elapsed"], 2)})
        if progress:
            done = b / SAMPLE_RATE
            progress(i, len(cuts) - 1, done, done / (time.perf_counter() - started))
    return segments, words, time.perf_counter() - started


def write_outputs(result: dict, out_dir: pathlib.Path, name: str):
    """Write NAME.json, NAME.srt and NAME.txt."""
    (out_dir / f"{name}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))
    (out_dir / f"{name}.srt").write_text(to_srt(result["words"]))
    (out_dir / f"{name}.txt").write_text(paragraphs(result["segments"]))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source", help="audio/video file, or a URL yt-dlp understands")
    p.add_argument("-o", "--out-dir", default=".", help="where to write outputs (default: .)")
    p.add_argument("--name", help="output base name (default: video id or file stem)")
    p.add_argument("--model", choices=list(MODELS), default=server.DEFAULT_MODEL)
    p.add_argument("--language", choices=LANGUAGES, help="default: auto-detect")
    p.add_argument("--mode", choices=["verbatim", "clean"], default="clean")
    p.add_argument("--window", type=float, default=120.0,
                   help="approximate seconds of audio per inference call (default: 120)")
    p.add_argument("--keep-audio", action="store_true", help="keep the downloaded audio next to the outputs")
    args = p.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        if is_url(args.source):
            print(f"Downloading {args.source} ...", file=sys.stderr)
            path, meta = download(args.source, pathlib.Path(tmp))
            name = args.name or meta["id"]
            if args.keep_audio:
                shutil.copy(path, out_dir / f"{name}{path.suffix}")
        else:
            path = pathlib.Path(args.source)
            meta = {"title": path.name}
            name = args.name or path.stem
        audio = decode_file(path)

    duration = len(audio) / SAMPLE_RATE
    print(f"{duration / 60:.1f} min of audio", file=sys.stderr)

    ensure_model(args.model)

    def progress(i, n, done, rate):
        print(f"  [{i}/{n}] {srt_time(done)[:8]} / {srt_time(duration)[:8]}"
              f"  ({rate:.0f}x realtime)", file=sys.stderr)

    segments, words, total = transcribe_audio(audio, args.model, args.language, args.mode, args.window, progress)
    result = {
        "source": args.source, **meta, "model": MODELS[args.model]["id"], "language": args.language,
        "mode": args.mode, "device": server.state["device"], "duration": round(duration, 3),
        "elapsed": round(total, 2), "segments": segments, "words": words,
    }
    write_outputs(result, out_dir, name)
    print(f"Done in {total:.0f}s ({duration / total:.0f}x realtime). "
          f"Wrote {out_dir / name}.{{txt,srt,json}}", file=sys.stderr)


if __name__ == "__main__":
    main()
