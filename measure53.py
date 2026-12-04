#!/usr/bin/env python3
"""pose53 variant seam check: head (hold->blend) and tail (action->hold)
boundary diffs for every variant clip in a directory.
Same gray 176x312 metric as diag53.py. Usage: measure53.py <clips_dir>
"""
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

try:
    import imageio_ffmpeg
    FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
except Exception:
    FFMPEG = "ffmpeg"

W, H = 176, 312
VAR = re.compile(r"_(aa|ab|ba|bb)$")


def decode(path):
    p = subprocess.run([FFMPEG, "-v", "error", "-i", str(path), "-f", "rawvideo",
                        "-pix_fmt", "gray", "-s", f"{W}x{H}", "-"],
                       capture_output=True, check=True)
    raw = p.stdout
    n = len(raw) // (W * H)
    return np.frombuffer(raw[: n * W * H], np.uint8).reshape(n, H, W)


def main():
    clips_dir = Path(sys.argv[1])
    paths = sorted(p for p in clips_dir.glob("*.mp4") if VAR.search(p.stem))
    print(f"variants={len(paths)}")
    worst_head = worst_tail = 0.0
    for path in paths:
        f = decode(path).astype(np.int16)
        d = np.abs(np.diff(f, axis=0)).mean(axis=(1, 2))
        head = float(d[7])              # last head-hold frame -> first blend frame
        tail = float(d[len(f) - 9])     # last action frame -> first tail-hold frame
        worst_head = max(worst_head, head)
        worst_tail = max(worst_tail, tail)
        print(f"{path.name} n={len(f)} head_d7={head:.2f} tail_edge={tail:.2f}")
    print(f"worst_head={worst_head:.2f} worst_tail={worst_tail:.2f}")


if __name__ == "__main__":
    main()
