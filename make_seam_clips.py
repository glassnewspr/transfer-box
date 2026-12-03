#!/usr/bin/env python3
"""Build frame-identical-seam gesture clip variants.

For each base motion clip (starts/ends near pose A) and each direction
X->Y in {aa, ab, ba, bb}, produce a variant whose:
  - first HOLD frames are exactly the source ref image (X),
  - last HOLD frames are exactly the target ref image (Y),
  - interior transitions to/from a differing pose use a BLEND-frame settle
    (alpha ramp between two stills / held frames) INSIDE the clip,
  - seams themselves are hard cuts on identical frames (handled by the mux).

Usage: make_seam_clips.py <clips_dir> <ref_a> <ref_b> <out_dir>
Inputs/outputs are mp4 (video only). Frames are handled at the base clip's
own size/fps. Deterministic: same inputs -> same outputs.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

import os

FFMPEG = os.environ.get("FFMPEG", "ffmpeg")
HOLD = 8        # frames of exact ref still at each end (~0.33s at 24fps)
BLEND = 12      # interior settle-blend frames (~0.5s at 24fps)


def probe(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,r_frame_rate",
         "-of", "csv=p=0", str(path)], capture_output=True, text=True).stdout.strip()
    w, h, fr = out.split(",")
    num, den = fr.split("/")
    return int(w), int(h), int(num) / int(den)


def load_frames(path, w, h):
    raw = subprocess.run(
        [FFMPEG, "-v", "error", "-i", str(path), "-f", "rawvideo",
         "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
    n = len(raw) // (w * h * 3)
    return np.frombuffer(raw[: n * w * h * 3], dtype=np.uint8).reshape(n, h, w, 3).copy()


def load_ref(path, w, h):
    img = Image.open(path).convert("RGB").resize((w, h), Image.LANCZOS)
    return np.asarray(img, dtype=np.uint8)


def blend(a, b, n):
    """n frames alpha-ramping a->b (endpoints excluded: a is the frame before,
    b is the frame after; the ramp frames sit strictly between)."""
    out = []
    for i in range(1, n + 1):
        t = i / (n + 1)
        out.append(np.clip(a.astype(np.float32) * (1 - t) + b.astype(np.float32) * t,
                           0, 255).astype(np.uint8))
    return out


def encode(frames, path, fps):
    h, w = frames[0].shape[:2]
    p = subprocess.run(
        [FFMPEG, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
         "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
         "-preset", "medium", str(path)], input=b"".join(f.tobytes() for f in frames))
    if p.returncode != 0:
        raise RuntimeError(f"encode failed for {path}")


def build(motion, ref_src, ref_dst, same_src, same_dst):
    """Assemble one variant. motion: (n,h,w,3) frames starting/ending near A."""
    first, last = motion[0], motion[-1]
    out = [ref_src] * HOLD
    if not same_src:
        out += blend(ref_src, first, BLEND)
    out += [f for f in motion]
    if not same_dst:
        out += blend(last, ref_dst, BLEND)
    out += [ref_dst] * HOLD
    return out


def main():
    clips_dir, ref_a_path, ref_b_path, out_dir = map(Path, sys.argv[1:5])
    out_dir.mkdir(parents=True, exist_ok=True)
    bases = sorted(clips_dir.glob("*.mp4"))
    bases = [b for b in bases if not any(s in b.stem for s in ("_aa", "_ab", "_ba", "_bb"))]
    for base in bases:
        w, h, fps = probe(base)
        motion = load_frames(base, w, h)
        ref_a = load_ref(ref_a_path, w, h)
        ref_b = load_ref(ref_b_path, w, h)
        variants = {
            "aa": build(motion, ref_a, ref_a, True, True),
            "ab": build(motion, ref_a, ref_b, True, False),
            "ba": build(motion, ref_b, ref_a, False, True),
            "bb": build(motion, ref_b, ref_b, False, False),
        }
        for suffix, frames in variants.items():
            dst = out_dir / f"{base.stem}_{suffix}.mp4"
            encode(frames, dst, fps)
            print(f"{dst.name}: {len(frames)} frames @ {fps:g}fps "
                  f"({len(frames) / fps:.2f}s)")


if __name__ == "__main__":
    main()
