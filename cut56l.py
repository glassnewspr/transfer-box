#!/usr/bin/env python3
"""CUT56L: cut viewing clips from keep56l segments at segment granularity.

Clips: for each pose switch, [switch-12s, switch+8s]; plus one pure-speech
clip [58s, 78s]. Switch media times are read from the runner log's diag56
switch lines (video_frames/25) when available, else fall back to the
120 s-interval estimates [121, 248, 376]. Prints md5 + size per clip.
"""
import hashlib
import os
import re
import subprocess
import sys

KEEP = "/root/keep56l"
LOG = "/root/p2work_v17_43/live_val56l.log"
OUT = "/root/clips56l"
FF = ("/usr/local/miniconda3/envs/ditto/lib/python3.10/site-packages/"
      "imageio_ffmpeg/binaries/ffmpeg-linux64-v4.2.2")
FPS = 25


def switch_times():
    times = []
    try:
        with open(LOG, "r", errors="replace") as f:
            for line in f:
                if "diag56" in line and "event=switch" in line:
                    m = re.search(r"video_frames=(\d+)", line)
                    if m:
                        times.append(int(m.group(1)) / FPS)
    except OSError:
        pass
    if len(times) != 3:
        print("switch times from log unusable (%r), using estimates"
              % (times,))
        return [121.0, 248.0, 376.0]
    return times


def cut(name, t0, t1):
    i0, i1 = int(t0 // 2), int(-(-t1 // 2))
    cat = "/tmp/cut56_%s.ts" % name
    with open(cat, "wb") as out:
        for i in range(i0, i1):
            with open(os.path.join(KEEP, "segment_%06d.ts" % i), "rb") as f:
                out.write(f.read())
    dst = os.path.join(OUT, name + ".mp4")
    subprocess.run([FF, "-y", "-v", "error", "-i", cat,
                    "-c:v", "libx264", "-preset", "veryfast",
                    "-c:a", "aac", "-b:a", "96k", dst],
                   check=True)
    data = open(dst, "rb").read()
    print("%s media=%.1f-%.1fs bytes=%d md5=%s"
          % (name, i0 * 2, i1 * 2, len(data),
             hashlib.md5(data).hexdigest()))


def main():
    os.makedirs(OUT, exist_ok=True)
    sw = switch_times()
    print("switch media times: %s" % [round(t, 1) for t in sw])
    for k, t in enumerate(sw, 1):
        cut("sw%d" % k, t - 12, t + 8)
    cut("pure1", 58, 78)
    print("CUT56L done")


if __name__ == "__main__":
    main()
