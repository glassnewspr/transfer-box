#!/usr/bin/env python3
"""shadow_repro3.py — re-setup 后帧流为何变涓流 + 状态是否真重置，三臂对照。

  v20: fresh B，start 后 20 秒，存全部帧（npy）+ MAD 序列 —— fresh 轨迹基准
  v21: 对照：B start 8s -> stop -> start（不 re-setup）15s，帧率与间隔
  v22: B start 8s -> stop -> re-setup -> start 30s，帧率/间隔/chunks_fed 采样 + 存帧
用法：python shadow_repro3.py <variant>
"""
from __future__ import annotations

import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, "/root/shadow_fresh_in")
sys.path.insert(0, "/root/p2work_v17_43")
os.chdir("/root/p2work_v17_43")

from shadow_fresh import cfg_for, load_ref_gray, ENDPOINTS, REFS  # noqa: E402
from shadow_repro2 import re_setup  # noqa: E402
from livebiz.ditto_engine import DittoEngine  # noqa: E402

OUT = "/root/shadow_fresh_out"


def mark(msg):
    print(f"STAGE {msg}", flush=True)


class FrameSink:
    def __init__(self, ref_gray):
        self.ref = ref_gray
        self.items = []  # (t_perf, mad, gray270)

    def write_frame(self, frame, fmt="rgb"):
        arr = np.asarray(frame)
        if arr.ndim == 3 and arr.shape[2] == 3:
            gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        else:
            gray = arr
        small = cv2.resize(gray, (270, 480), interpolation=cv2.INTER_AREA)
        mad = float(np.abs(small.astype(np.int16) - self.ref.astype(np.int16)).mean())
        self.items.append((time.perf_counter(), mad, small))

    def save(self, name):
        if not self.items:
            return
        t0 = self.items[0][0]
        series = [(round(t - t0, 3), round(m, 3)) for t, m, _ in self.items]
        frames = np.stack([g for _, _, g in self.items])
        np.save(os.path.join(OUT, name + ".npy"), frames)
        with open(os.path.join(OUT, name + ".json"), "w") as f:
            json.dump(series, f)

    def gaps_report(self, items):
        if len(items) < 2:
            return "n<2"
        ts = [t for t, _, _ in items]
        gaps = np.diff(ts) * 1000
        return (f"n={len(items)} mean={gaps.mean():.0f}ms p95={np.percentile(gaps, 95):.0f}ms "
                f"max={gaps.max():.0f}ms")


def build(tag):
    sink = FrameSink(load_ref_gray(ENDPOINTS["B"]))
    eng = DittoEngine(cfg_for(REFS["B"], f"/tmp/repro3_out_{tag}"), sink=sink)
    return eng, sink


def v20():
    eng, sink = build("v20")
    mark(f"v20 warmup -> {eng.warmup()}")
    mark(f"v20 start -> {eng.start_stream()}")
    time.sleep(20.0)
    mark(f"v20 {sink.gaps_report(sink.items)}")
    sink.save("frames_v20_freshB")
    eng.stop_stream(); eng.close(); mark("v20 DONE")


def v21():
    eng, sink = build("v21")
    mark(f"v21 warmup -> {eng.warmup()}")
    mark(f"v21 start1 -> {eng.start_stream()}")
    time.sleep(8.0)
    n1 = len(sink.items)
    mark(f"v21 first-leg {sink.gaps_report(sink.items)}")
    eng.stop_stream(); mark("v21 stopped")
    mark(f"v21 start2 -> {eng.start_stream()}")
    time.sleep(15.0)
    leg2 = sink.items[n1:]
    mark(f"v21 second-leg {sink.gaps_report(leg2)}")
    eng.stop_stream(); eng.close(); mark("v21 DONE")


def v22():
    eng, sink = build("v22")
    mark(f"v22 warmup -> {eng.warmup()}")
    mark(f"v22 start1 -> {eng.start_stream()}")
    time.sleep(8.0)
    n1 = len(sink.items)
    mark(f"v22 first-leg {sink.gaps_report(sink.items)}")
    eng.stop_stream(); mark("v22 stopped")
    t0 = time.perf_counter()
    re_setup(eng)
    mark(f"v22 re-setup ok in {time.perf_counter() - t0:.2f}s")
    mark(f"v22 start2 -> {eng.start_stream()}")
    for i in range(6):
        time.sleep(5.0)
        mark(f"v22 +{(i + 1) * 5}s frames_leg2={len(sink.items) - n1} chunks_fed={eng.chunks_fed}")
    leg2 = sink.items[n1:]
    mark(f"v22 second-leg {sink.gaps_report(leg2)}")
    if leg2:
        t0 = leg2[0][0]
        series = [(round(t - t0, 3), round(m, 3)) for t, m, _ in leg2]
        frames = np.stack([g for _, _, g in leg2])
        np.save(os.path.join(OUT, "frames_v22_resetupB.npy"), frames)
        with open(os.path.join(OUT, "frames_v22_resetupB.json"), "w") as f:
            json.dump(series, f)
    eng.stop_stream(); eng.close(); mark("v22 DONE")


if __name__ == "__main__":
    {"v20": v20, "v21": v21, "v22": v22}[sys.argv[1]]()
