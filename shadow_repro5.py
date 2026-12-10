#!/usr/bin/env python3
"""shadow_repro5.py — 复现并定位 v30 在 150s 漂移后停/复位卡死的问题。

已知：v31 短流（6s）软复位完全正常（两次，0.11s，帧流恢复）；
v30 流 150s 后主线程卡在 drift 标记之后十余分钟，帧却一直出。
本脚本：每子步打点 + faulthandler 卡死自动打全线程栈 + 复位前队列水位 + 轻 sink（不存帧）。

  v32: B 漂移 150s -> 打点版 stop+软复位 -> start 25s，看帧率与 MAD 轨迹
用法：python shadow_repro5.py v32
"""
from __future__ import annotations

import faulthandler
import os
import queue as queue_mod
import sys
import time

sys.path.insert(0, "/root/shadow_fresh_in")
sys.path.insert(0, "/root/p2work_v17_43")
os.chdir("/root/p2work_v17_43")

from shadow_fresh import CaptureSink, cfg_for, load_ref_gray, ENDPOINTS, REFS  # noqa: E402
from livebiz.ditto_engine import DittoEngine  # noqa: E402


def mark(msg):
    print(f"STAGE {msg}", flush=True)


def buckets(items, t0):
    b = {}
    for t, m in items:
        b.setdefault(int(t - t0), []).append(m)
    return " ".join(f"{k}:{sum(v) / len(v):.1f}" for k, v in sorted(b.items()))


def queue_sizes(sdk):
    names = ["audio2motion_queue", "motion_stitch_queue", "warp_f3d_queue",
             "decode_f3d_queue", "putback_queue", "writer_queue"]
    return " ".join(f"{n.split('_')[0]}={getattr(sdk, n).qsize()}" for n in names)


def v32():
    sink = CaptureSink(load_ref_gray(ENDPOINTS["B"]))
    eng = DittoEngine(cfg_for(REFS["B"], "/tmp/repro5_out_v32"), sink=sink)
    mark(f"v32 warmup -> {eng.warmup()}")
    mark(f"v32 start -> {eng.start_stream()}")
    time.sleep(150.0)
    drift = list(sink.frames)
    mark(f"v32 drift frames={len(drift)} chunks_fed={eng.chunks_fed}")
    if drift:
        mark(f"v32 drift head buckets: {buckets(drift[:500], drift[0][0])}")
        mark(f"v32 drift tail buckets: {buckets(drift[-500:], drift[-500][0])}")
    sdk = eng._sdk
    mark(f"v32 queues before stop: {queue_sizes(sdk)}")
    faulthandler.dump_traceback_later(20, repeat=True)
    mark("v32 calling stop_stream")
    eng.stop_stream()
    mark("v32 stop_stream returned")
    mark(f"v32 queues after stop: {queue_sizes(sdk)}")
    try:
        sdk.audio2motion_queue.put(None, timeout=10)
        mark("v32 None put ok")
    except queue_mod.Full:
        mark(f"v32 None put FULL (queue saturated): {queue_sizes(sdk)}")
        raise
    for i, t in enumerate(sdk.thread_list):
        t.join(timeout=15)
        mark(f"v32 thread{i} joined alive={t.is_alive()}")
    kwargs = {}
    if eng.sampling_timesteps is not None:
        kwargs["sampling_timesteps"] = eng.sampling_timesteps
    t0 = time.perf_counter()
    sdk.setup(eng.reference, eng.output_path, **kwargs)
    sdk.writer = eng._adapter
    mark(f"v32 setup done in {time.perf_counter() - t0:.2f}s exc={sdk.worker_exception}")
    faulthandler.cancel_dump_traceback_later()
    n0 = len(sink.frames)
    mark(f"v32 restart -> {eng.start_stream()}")
    time.sleep(25.0)
    leg = sink.frames[n0:]
    mark(f"v32 after-reset frames={len(leg)}")
    if leg:
        mark(f"v32 after-reset buckets: {buckets(leg, leg[0][0])}")
        mark(f"v32 after-reset min MAD={min(m for _, m in leg):.2f}")
    eng.stop_stream(); eng.close(); mark("v32 DONE")


if __name__ == "__main__":
    v32()
