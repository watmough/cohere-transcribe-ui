"""Content checks for uploads: frame extraction, perceptual hashes and an image classifier.

Used by service.py when SUMMARIZER_UPLOAD_PRECHECK is on. Frames are decoded with PyAV, whose
bundled FFmpeg includes decoders (e.g. HEVC from iPhones) that some distribution builds leave out.

The classifier is any Hugging Face image-classification model; the default,
Falconsai/nsfw_image_detection (Apache-2.0), labels images "normal" or "nsfw". It is a filter,
not proof: expect occasional false positives (swimwear, medical, art) and misses, and tune the
threshold on your own material.
"""
from __future__ import annotations

import io
import threading

import numpy as np
from PIL import Image

FRAME_WIDTH = 224

_lock = threading.Lock()
_pipe = None


# --------------------------------------------------------------------------- media

def probe(path) -> dict:
    """{"video": bool, "duration": seconds}. Cover art in audio files doesn't count as video."""
    import av
    with av.open(str(path)) as c:
        video = [s for s in c.streams.video if not _attached_pic(s)]
        duration = (c.duration or 0) / 1_000_000
        if not duration and video and video[0].duration:
            duration = float(video[0].duration * video[0].time_base)
        return {"video": bool(video), "duration": duration}


def _attached_pic(stream) -> bool:
    try:
        import av
        return bool(stream.disposition & av.stream.Disposition.attached_pic)
    except Exception:
        return False


def frames_at(path, times: list[float], width: int = FRAME_WIDTH) -> list[Image.Image]:
    """The frame showing at each time (the last frame starting at or before it), scaled to width.

    That matches what a browser shows after setting video.currentTime = t."""
    import av
    out = []
    with av.open(str(path)) as c:
        s = next(s for s in c.streams.video if not _attached_pic(s))
        s.thread_type = "AUTO"
        for t in times:
            c.seek(max(0, int(t / s.time_base)), stream=s, backward=True, any_frame=False)
            best = None
            for f in c.decode(s):
                if f.time is None:
                    continue
                if f.time > t + 0.001 and best is not None:
                    break
                best = f
                if f.time > t + 0.001:          # seek landed after t (first frame): take it
                    break
            if best is None:
                raise ValueError(f"no frame decoded at {t:.2f}s")
            img = best.to_image()
            out.append(img.resize((width, max(1, round(img.height * width / img.width)))))
    return out


def decode_jpeg(data: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(data))
    img.load()
    if img.width > 1024 or img.height > 1024:
        raise ValueError("frame too large")
    return img.convert("RGB")


# --------------------------------------------------------------------------- perceptual hash

_N = 32
_DCT = np.array([[np.cos(np.pi * (2 * x + 1) * u / (2 * _N)) for x in range(_N)] for u in range(_N)])


def phash(img: Image.Image) -> int:
    """64-bit DCT perceptual hash: stable across scaling, JPEG and small decoding differences."""
    a = np.asarray(img.convert("L").resize((_N, _N), Image.Resampling.LANCZOS), dtype=np.float64)
    low = (_DCT @ a @ _DCT.T)[:8, :8].flatten()[1:]           # drop the DC term
    bits = low > np.median(low)
    return int("".join("1" if b else "0" for b in bits), 2)


def distance(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def best_distance(client_hash: int, server_img: Image.Image) -> int:
    """Closest match over the four rotations (browsers apply rotation metadata; decoders may not)."""
    return min(distance(client_hash, phash(server_img.rotate(r, expand=True))) for r in (0, 90, 180, 270))


# --------------------------------------------------------------------------- classifier

def _device():
    import torch
    if torch.cuda.is_available():          # also true for ROCm builds
        return 0
    if torch.backends.mps.is_available():
        return "mps"
    return -1


def scores(images: list[Image.Image], model: str, unsafe_labels: set[str]) -> list[float]:
    """For each image, the probability (0-1) that it belongs to one of the unsafe labels."""
    global _pipe
    if not images:
        return []
    with _lock:
        if _pipe is None or _pipe.model.name_or_path != model:
            from transformers import pipeline
            _pipe = pipeline("image-classification", model=model, device=_device())
        results = _pipe([im.convert("RGB") for im in images], top_k=None, batch_size=16)
    return [sum(r["score"] for r in res if r["label"].lower() in unsafe_labels) for res in results]
