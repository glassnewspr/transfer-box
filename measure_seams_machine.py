#!/usr/bin/env python3
"""机上版接缝量测：observe 四帧 PNG -> 270x480 灰度 MAD + dL + 704x1248 头部平移。
口径同本地 measure_seams.py，仅解码由 ffmpeg 改为 PIL resize。
Usage: measure_seams_machine.py <observe_run_dir>"""
import glob
import sys

import numpy as np
from PIL import Image

FR = sys.argv[1]
W, H = 270, 480
FW, FH = 704, 1248
HEAD_ROWS, R = 600, 60


def decode(path, w, h):
    im = Image.open(path).convert("L").resize((w, h), Image.BILINEAR)
    return np.asarray(im).copy()


def mad(a, b):
    return float(np.abs(a.astype(np.float32) - b.astype(np.float32)).mean())


def head_shift(a, b):
    tmpl = a[R:HEAD_ROWS - R, R:FW - R].astype(np.float32)
    bf = b.astype(np.float32)
    best = (1e9, 0, 0)
    for dy in range(-R, R + 1):
        for dx in range(-R, R + 1):
            win = bf[R + dy:HEAD_ROWS - R + dy, R + dx:FW - R + dx]
            d = np.abs(tmpl - win).mean()
            if d < best[0]:
                best = (float(d), dx, dy)
    m, dx, dy = best
    return m, (dx * dx + dy * dy) ** 0.5


for t in (1, 2, 3):
    files = sorted(glob.glob(f"{FR}/t{t:03d}_*_*.png"))
    d = {}
    for f in files:
        parts = f.split("/")[-1][:-4].split("_")
        slot = "_".join(parts[3:])
        d[slot] = f
    print(f"trans{t} slots={sorted(d)}", flush=True)
    pre = decode(d["pre_live"], W, H); cf = decode(d["clip_first"], W, H)
    ct = decode(d["clip_tail"], W, H); post = decode(d["post_live"], W, H)
    preF = decode(d["pre_live"], FW, FH); cfF = decode(d["clip_first"], FW, FH)
    ctF = decode(d["clip_tail"], FW, FH); postF = decode(d["post_live"], FW, FH)
    e_mad = mad(pre, cf); e_dl = float(cf.mean() - pre.mean())
    x_mad = mad(ct, post); x_dl = float(post.mean() - ct.mean())
    _, e_sh = head_shift(preF, cfF)
    _, x_sh = head_shift(ctF, postF)
    print(f"trans{t} ENTRY mad={e_mad:.2f} shift={e_sh:.2f}px dL={e_dl:+.2f} | EXIT mad={x_mad:.2f} shift={x_sh:.2f}px dL={x_dl:+.2f}", flush=True)
print("MEASURE_DONE")
