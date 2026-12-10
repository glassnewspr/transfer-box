#!/usr/bin/env python3
"""机上切验收片段：按 live_p2c.log 的 frame_saved 时刻，从 keepP2c 拼合流切三段。
每段 = 切换前 13 秒 + 切换后 9 秒（覆盖手势全程与接缝两侧）。
产物 /root/acc_t1_ab.mp4 /root/acc_t2_ba.mp4 /root/acc_t3_ab.mp4"""
import glob
import re
import subprocess
import sys
from datetime import datetime

import imageio_ffmpeg

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
LOG = "/root/live_p2c.log"
SEGDIR = "/root/keepP2c"
FULL = "/root/full_p2c.ts"

raw = open(LOG, "rb").read().decode("utf-8", "ignore").replace("\r", "\n")
ts_re = re.compile(r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})")


def parse(line):
    m = ts_re.search(line)
    return datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S") if m else None


lines = raw.splitlines()
start = None
for ln in lines:
    start = parse(ln)
    if start:
        break
switches = []
for ln in lines:
    if "event=frame_saved" in ln and "slot=clip_first" in ln:
        t = parse(ln)
        m = re.search(r"trans=(\d) dir=(\w+)", ln)
        if t and m:
            switches.append((int(m.group(1)), m.group(2), (t - start).total_seconds()))
print("run_start:", start, "switches:", switches, flush=True)

segs = sorted(glob.glob(f"{SEGDIR}/segment_*.ts"))
print("segments:", len(segs), flush=True)
with open(FULL, "wb") as out:
    for s in segs:
        out.write(open(s, "rb").read())

for trans, d, off in switches:
    ss = max(0.0, off - 13)
    outp = f"/root/acc_t{trans}_{d}.mp4"
    p = subprocess.run([FFMPEG, "-v", "error", "-ss", f"{ss:.2f}", "-i", FULL,
                        "-t", "22", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
                        "-c:a", "aac", "-y", outp], capture_output=True)
    print(outp, "rc=", p.returncode, p.stderr.decode()[:200], flush=True)
print("CUT_DONE")
