#!/usr/bin/env python3
"""shadow_repro2.py — 验证「不关 SDK、原地 re-setup」能否重置 fresh 状态。

背景：repro 第一轮钉死 setup-after-close 必 segfault（v2/v3/v4），但同一 SDK 对象
重复 setup 未测。若 re-setup 可行，fresh 重建不必关/建引擎，只需对待机引擎的 SDK
重跑一次 setup（同参考图）即可回到 fresh 早期态。

变体（独立进程）：
  v8 : B: warmup -> start 3s -> stop -> 对同一 SDK 直接再 setup(同ref) -> start -> 12s MAD 序列
  v10: B: warmup -> (start 2s -> stop -> re-setup) x3 循环，看第 3 次 re-setup 是否仍健康
  v11: B: 两段对照（同进程先后两个独立引擎对象不可行——会触发 setup-after-close；
       故 v11 只测 re-setup 后的喂语音轨迹，fresh 喂语音轨迹由 v12 测）
  v12: B: fresh warmup -> start -> say_audio(语音) -> 20s MAD 序列
  v13: B: warmup -> start 3s -> stop -> re-setup -> start -> say_audio(语音) -> 20s MAD 序列
用法：python shadow_repro2.py <variant>
"""
from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, "/root/shadow_fresh_in")
sys.path.insert(0, "/root/p2work_v17_43")
os.chdir("/root/p2work_v17_43")

from shadow_fresh import CaptureSink, cfg_for, load_ref_gray, ENDPOINTS, REFS  # noqa: E402
from livebiz.ditto_engine import DittoEngine  # noqa: E402

AUDIO = "/tmp/utt.wav"


def mark(msg):
    print(f"STAGE {msg}", flush=True)


def build(side, tag):
    sink = CaptureSink(load_ref_gray(ENDPOINTS[side]))
    eng = DittoEngine(cfg_for(REFS[side], f"/tmp/repro2_out_{tag}"), sink=sink)
    return eng, sink


def re_setup(eng):
    """绕过 warmup 的幂等门，对现有 SDK 对象原地再 setup 一次（与 warmup 内部同款调用）。"""
    sdk = eng._sdk
    if sdk is None:
        raise RuntimeError("no sdk yet")
    kwargs = {}
    if eng.sampling_timesteps is not None:
        kwargs["sampling_timesteps"] = eng.sampling_timesteps
    sdk.setup(eng.reference, eng.output_path, **kwargs)
    sdk.writer = eng._adapter


def dump_series(sink, name):
    frames = sink.snapshot()
    series = [(round(t - frames[0][0], 2), round(m, 2)) for t, m in frames] if frames else []
    with open(f"/root/shadow_fresh_out/{name}", "w") as f:
        json.dump(series, f)
    mads = [m for _, m in series]
    first_le2 = next((t for t, m in series if m <= 2.0), None)
    return len(series), (min(mads) if mads else None), first_le2


def v8():
    eng, sink = build("B", "v8")
    mark(f"v8 warmup -> {eng.warmup()}")
    mark(f"v8 start -> {eng.start_stream()}")
    time.sleep(3.0)
    n0 = len(sink.snapshot())
    mark(f"v8 frames_before={n0}")
    eng.stop_stream(); mark("v8 stopped")
    t0 = time.perf_counter()
    re_setup(eng)
    mark(f"v8 re-setup ok in {time.perf_counter() - t0:.2f}s")
    mark(f"v8 restart -> {eng.start_stream()}")
    time.sleep(12.0)
    frames = sink.snapshot()[n0:]
    series = [(round(t - frames[0][0], 2), round(m, 2)) for t, m in frames] if frames else []
    with open("/root/shadow_fresh_out/series_v8_after_resetup.json", "w") as f:
        json.dump(series, f)
    mads = [m for _, m in series]
    mark(f"v8 after: frames={len(series)} min={min(mads) if mads else None} "
         f"first5={[m for _, m in series[:5]]}")
    eng.stop_stream(); eng.close(); mark("v8 DONE")


def v10():
    eng, sink = build("B", "v10")
    mark(f"v10 warmup -> {eng.warmup()}")
    for i in range(3):
        mark(f"v10 cycle{i} start -> {eng.start_stream()}")
        time.sleep(2.0)
        eng.stop_stream()
        t0 = time.perf_counter()
        re_setup(eng)
        mark(f"v10 cycle{i} re-setup ok in {time.perf_counter() - t0:.2f}s frames_total={len(sink.snapshot())}")
    mark(f"v10 final start -> {eng.start_stream()}")
    time.sleep(4.0)
    mark(f"v10 frames_total={len(sink.snapshot())}")
    eng.stop_stream(); eng.close(); mark("v10 DONE")


def speech_run(side, tag, do_resetup):
    if not os.path.exists(AUDIO):
        mark(f"{tag} NO_AUDIO")
        return
    eng, sink = build(side, tag)
    mark(f"{tag} warmup -> {eng.warmup()}")
    if do_resetup:
        mark(f"{tag} start1 -> {eng.start_stream()}")
        time.sleep(3.0)
        eng.stop_stream()
        t0 = time.perf_counter()
        re_setup(eng)
        mark(f"{tag} re-setup ok in {time.perf_counter() - t0:.2f}s")
        # re-setup 后用新 sink 计数：清空已收帧
        sink.frames.clear()
    mark(f"{tag} start -> {eng.start_stream()}")
    time.sleep(1.0)
    mark(f"{tag} say_audio -> {eng.say_audio(AUDIO)}")
    time.sleep(20.0)
    n, mn, f2 = dump_series(sink, f"series_speech_{tag}.json")
    mark(f"{tag} frames={n} min={mn} first<=2.0 at {f2}")
    eng.stop_stream(); eng.close(); mark(f"{tag} DONE")


if __name__ == "__main__":
    v = sys.argv[1]
    {"v8": v8, "v10": v10,
     "v12": lambda: speech_run("B", "v12", False),
     "v13": lambda: speech_run("B", "v13", True)}[v]()
