#!/usr/bin/env python3
"""shadow_repro7.py — 软复位生产化前三问：复位后闲置、不同台词、直播中复位争用。

  idle: B fresh 腿 -> 漂移 -> 软复位 -> 闲置 120 秒 -> 同腿，逐帧对比
  utter: B 静音/三句不同台词（均第 112 帧提交）各复位一腿，看接缝帧受台词影响多大
  contention: A 正在流时复位已漂移停机的 B，看 A 帧间隔
用法：python shadow_repro7.py idle|utter|contention
"""
from __future__ import annotations

import os
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, "/root/shadow_fresh_in")
sys.path.insert(0, "/root/p2work_v17_43")
os.chdir("/root/p2work_v17_43")

from shadow_fresh import cfg_for, load_ref_gray, ENDPOINTS, REFS  # noqa: E402
from shadow_repro3 import FrameSink  # noqa: E402
from shadow_repro4 import soft_reset  # noqa: E402
from livebiz.ditto_engine import DittoEngine  # noqa: E402
from long_test import build_tts  # noqa: E402

TEXTS = [
    "这款面霜的质地非常轻薄，吸收特别快，夏天用也不会觉得油腻，今天直播间还有专属优惠。",
    "姐妹们看过来，这件外套版型真的特别显瘦，肩线也做得很利落，穿上整个人都很精神。",
    "嗯，这个问题问得很好，我先给大家把尺码、库存和发货时间一次说清楚。",
]
IDX = [100, 112, 120, 123, 124, 130, 140, 160, 200]


def mark(msg):
    print(f"STAGE {msg}", flush=True)


def mad(a, b):
    return float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean())


def wait_count(sink, n, timeout=35.0):
    t0 = time.perf_counter()
    while len(sink.items) < n and time.perf_counter() - t0 < timeout:
        time.sleep(0.01)
    return len(sink.items)


def run_leg(eng, sink, pcm, tag, target=220):
    n0 = len(sink.items)
    mark(f"{tag} start -> {eng.start_stream()} n0={n0}")
    if pcm:
        got = wait_count(sink, n0 + 112)
        mark(f"{tag} commit frames={got-n0} enqueue={eng.enqueue(pcm)}")
    got = wait_count(sink, n0 + target)
    mark(f"{tag} frames={got-n0}")
    eng.stop_stream(); time.sleep(1.5)
    return sink.items[n0:n0 + target]


def compare(a, b, tag):
    n = min(len(a), len(b))
    pair = [mad(a[i][2], b[i][2]) for i in range(n)]
    mark(f"{tag} n={n} mean={np.mean(pair):.3f} max={np.max(pair):.3f} " +
         " ".join(f"i{i}={pair[i]:.3f}" for i in IDX if i < n))
    return pair


def build(side, tag):
    cfg = cfg_for(REFS[side], f"/tmp/repro7_out_{tag}")
    sink = FrameSink(load_ref_gray(ENDPOINTS[side]))
    return DittoEngine(cfg, sink=sink), sink, cfg


def idle():
    eng, sink, cfg = build("B", "idle")
    pcm = build_tts(cfg, False).synthesize(TEXTS[0]).pcm
    mark(f"idle warmup -> {eng.warmup()}")
    fresh = run_leg(eng, sink, pcm, "idle fresh")
    mark(f"idle drift start -> {eng.start_stream()}")
    time.sleep(45.0); eng.stop_stream(); time.sleep(1.5)
    t0 = time.perf_counter(); soft_reset(eng)
    mark(f"idle soft_reset total={time.perf_counter()-t0:.2f}s; sleeping 120s")
    time.sleep(120.0)
    leg = run_leg(eng, sink, pcm, "idle after120")
    compare(fresh, leg, "idle fresh-vs-reset120")
    eng.close(); mark("idle DONE")


def utter():
    eng, sink, cfg = build("B", "utter")
    tts = build_tts(cfg, False)
    pcms = [tts.synthesize(t).pcm for t in TEXTS]
    mark("utter pcm durations=" + ",".join(f"{len(p)/32000:.1f}" for p in pcms))
    mark(f"utter warmup -> {eng.warmup()}")
    legs = {}
    legs["silence"] = run_leg(eng, sink, None, "utter silence", target=200)
    for i, pcm in enumerate(pcms):
        soft_reset(eng)
        legs[f"text{i+1}"] = run_leg(eng, sink, pcm, f"utter text{i+1}", target=200)
    for name in ("text1", "text2", "text3"):
        compare(legs["silence"], legs[name], f"utter silence-vs-{name}")
    compare(legs["text1"], legs["text2"], "utter text1-vs-text2")
    compare(legs["text1"], legs["text3"], "utter text1-vs-text3")
    compare(legs["text2"], legs["text3"], "utter text2-vs-text3")
    eng.close(); mark("utter DONE")


def vram():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=memory.used",
                               "--format=csv,noheader,nounits"], capture_output=True,
                              text=True, timeout=5).stdout.strip()
    except Exception as e:
        return f"err:{e}"


def gap_report(items, t0, t1, tag):
    ts = [t for t, _, _ in items if t0 <= t <= t1]
    if len(ts) < 2:
        mark(f"{tag} frames={len(ts)}")
        return
    gaps = np.diff(ts) * 1000
    mark(f"{tag} frames={len(ts)} span={ts[-1]-ts[0]:.2f}s gap mean={gaps.mean():.0f}ms "
         f"p95={np.percentile(gaps,95):.0f}ms max={gaps.max():.0f}ms")


def contention():
    a, asink, _ = build("A", "contA")
    b, bsink, _ = build("B", "contB")
    mark(f"contention warmup A={a.warmup()} B={b.warmup()} vram={vram()}MB")
    mark(f"contention B drift start -> {b.start_stream()}")
    time.sleep(30.0); b.stop_stream(); time.sleep(1.5)
    mark(f"contention B stopped frames={len(bsink.items)}; A start -> {a.start_stream()}")
    time.sleep(12.0)
    t0 = time.perf_counter()
    soft_reset(b)
    t1 = time.perf_counter()
    mark(f"contention B soft_reset total={t1-t0:.2f}s vram={vram()}MB")
    time.sleep(12.0)
    a.stop_stream()
    items = list(asink.items)
    gap_report(items, t0 - 10, t0, "contention A before")
    gap_report(items, t0, t1 + 2, "contention A during+2s")
    gap_report(items, t1 + 2, t1 + 12, "contention A after")
    mark(f"contention B restart -> {b.start_stream()}")
    time.sleep(6.0); b.stop_stream()
    mark(f"contention B frames total={len(bsink.items)} vram={vram()}MB")
    a.close(); b.close(); mark("contention DONE")


if __name__ == "__main__":
    {"idle": idle, "utter": utter, "contention": contention}[sys.argv[1]]()
