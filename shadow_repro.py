#!/usr/bin/env python3
"""shadow_repro.py — 定位 close->重建 segfault 的最小复现 + 喂语音的 fresh 达标测试。

每个变体独立进程跑，阶段标记带 flush 打印，segfault 落在哪一步一目了然：
  v1: construct -> close -> construct
  v2: construct -> warmup -> close -> construct
  v3: construct -> warmup -> start -> stop -> close -> construct -> warmup -> start（完整重建链）
  v4: construct A -> construct B -> close A -> construct A2（先建后关、跨轮换）
  v6: B fresh: warmup -> start -> say_audio(缓存语音) -> 20 秒 MAD 序列
  v7: A fresh: 同 v6
用法：python shadow_repro.py <variant>（在 /root/p2work_v17_43 下，ditto 解释器）
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time

sys.path.insert(0, "/root/shadow_fresh_in")
sys.path.insert(0, "/root/p2work_v17_43")
os.chdir("/root/p2work_v17_43")

from shadow_fresh import CaptureSink, cfg_for, load_ref_gray, ENDPOINTS, REFS  # noqa: E402
from livebiz.ditto_engine import DittoEngine  # noqa: E402


def mark(msg):
    print(f"STAGE {msg}", flush=True)


def build(side, tag):
    sink = CaptureSink(load_ref_gray(ENDPOINTS[side]))
    eng = DittoEngine(cfg_for(REFS[side], f"/tmp/repro_out_{tag}"), sink=sink)
    return eng, sink


def find_audio():
    pats = [
        "/root/p2work_v17_43/tts_cache/*.wav",
        "/root/p2work_v17_43/tts_cache/*.mp3",
        "/root/tts_cache/*.wav",
        "/root/tts_cache/*.mp3",
        "/root/p2work_v17_43/tts_cache/*.pcm",
    ]
    for p in pats:
        for f in sorted(glob.glob(p)):
            if os.path.getsize(f) > 20000:
                return f
    return None


def v1():
    e1, _ = build("A", "v1a"); mark("v1 construct1 ok")
    e1.close(); mark("v1 close1 ok")
    e2, _ = build("A", "v1b"); mark("v1 construct2 ok")
    e2.close(); mark("v1 DONE")


def v2():
    e1, _ = build("A", "v2a"); mark("v2 construct1 ok")
    mark(f"v2 warmup1 -> {e1.warmup()}")
    e1.close(); mark("v2 close1 ok")
    e2, _ = build("A", "v2b"); mark("v2 construct2 ok")
    mark(f"v2 warmup2 -> {e2.warmup()}")
    e2.close(); mark("v2 DONE")


def v3():
    e1, s1 = build("B", "v3a"); mark("v3 construct1 ok")
    mark(f"v3 warmup1 -> {e1.warmup()}")
    mark(f"v3 start1 -> {e1.start_stream()}")
    time.sleep(3.0)
    mark(f"v3 frames1={len(s1.snapshot())}")
    e1.stop_stream(); mark("v3 stop1 ok")
    e1.close(); mark("v3 close1 ok")
    e2, s2 = build("B", "v3b"); mark("v3 construct2 ok")
    mark(f"v3 warmup2 -> {e2.warmup()}")
    mark(f"v3 start2 -> {e2.start_stream()}")
    time.sleep(5.0)
    mark(f"v3 frames2={len(s2.snapshot())}")
    e2.stop_stream(); e2.close(); mark("v3 DONE")


def v4():
    ea, _ = build("A", "v4a"); mark("v4 constructA ok")
    mark(f"v4 warmupA -> {ea.warmup()}")
    eb, _ = build("B", "v4b"); mark("v4 constructB ok")
    mark(f"v4 warmupB -> {eb.warmup()}")
    ea.close(); mark("v4 closeA ok")
    ea2, _ = build("A", "v4a2"); mark("v4 constructA2 ok")
    mark(f"v4 warmupA2 -> {ea2.warmup()}")
    ea2.close(); eb.close(); mark("v4 DONE")


def speech(side, tag):
    audio = find_audio()
    mark(f"{tag} audio={audio}")
    if not audio:
        mark(f"{tag} NO_AUDIO_FILE")
        return
    eng, sink = build(side, tag)
    mark(f"{tag} warmup -> {eng.warmup()}")
    mark(f"{tag} start -> {eng.start_stream()}")
    time.sleep(1.0)
    mark(f"{tag} say_audio -> {eng.say_audio(audio)}")
    t0 = time.perf_counter()
    time.sleep(20.0)
    frames = sink.snapshot()
    series = [(round(t - frames[0][0], 2), round(m, 2)) for t, m in frames] if frames else []
    out = f"/root/shadow_fresh_out/series_speech_{side}.json"
    with open(out, "w") as f:
        json.dump(series, f)
    mads = [m for _, m in series]
    first_le2 = next((t for t, m in series if m <= 2.0), None)
    mark(f"{tag} frames={len(series)} min={min(mads) if mads else None} first<=2.0 at {first_le2}")
    eng.stop_stream(); eng.close(); mark(f"{tag} DONE")


if __name__ == "__main__":
    v = sys.argv[1]
    {"v1": v1, "v2": v2, "v3": v3, "v4": v4,
     "v6": lambda: speech("B", "v6"),
     "v7": lambda: speech("A", "v7")}[v]()
