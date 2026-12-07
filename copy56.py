#!/usr/bin/env python3
"""COPY56: snapshot HLS segments RELIABLY during a validation run.

The old snaphelp copied segments the moment they appeared, so about half
the copies are 0-byte or truncated. This copier only copies a segment once
it has been SUPERSEDED in the playlist (i.e. ffmpeg has closed it), and
re-copies whenever the size differs. It stops after the runner log shows
EXIT: plus one final sweep.

Usage: copy56.py <hls_dir> <keep_dir> <live_log> [max_seconds]
"""
import os
import re
import shutil
import sys
import time

HLS_DIR, KEEP_DIR, LIVE_LOG = sys.argv[1], sys.argv[2], sys.argv[3]
MAX_S = int(sys.argv[4]) if len(sys.argv) > 4 else 1500
PLAYLIST = os.path.join(HLS_DIR, "live.m3u8")
SEG_RE = re.compile(r"segment_\d+\.ts")


def listed_segments():
    try:
        with open(PLAYLIST, "r", errors="replace") as f:
            return SEG_RE.findall(f.read())
    except OSError:
        return []


def copy_if_stale(name):
    src = os.path.join(HLS_DIR, name)
    dst = os.path.join(KEEP_DIR, name)
    try:
        ssize = os.path.getsize(src)
    except OSError:
        return
    if ssize == 0:
        return
    try:
        if os.path.getsize(dst) == ssize:
            return
    except OSError:
        pass
    shutil.copyfile(src, dst)


def sweep(final=False):
    segs = listed_segments()
    todo = segs if final else segs[:-1]  # last listed is still being written
    for name in todo:
        copy_if_stale(name)


def main():
    os.makedirs(KEEP_DIR, exist_ok=True)
    t0 = time.time()
    while time.time() - t0 < MAX_S:
        sweep()
        try:
            with open(LIVE_LOG, "r", errors="replace") as f:
                if "EXIT:" in f.read():
                    break
        except OSError:
            pass
        time.sleep(1)
    time.sleep(3)
    sweep(final=True)
    # also copy the final playlist state
    try:
        shutil.copyfile(PLAYLIST, os.path.join(KEEP_DIR, "live.m3u8"))
    except OSError:
        pass
    files = [f for f in os.listdir(KEEP_DIR) if f.endswith(".ts")]
    total = sum(os.path.getsize(os.path.join(KEEP_DIR, f)) for f in files)
    small = [f for f in files
             if os.path.getsize(os.path.join(KEEP_DIR, f)) < 50000]
    print("COPY56 done segments=%d total_bytes=%d small=%s"
          % (len(files), total, sorted(small)))


if __name__ == "__main__":
    main()
