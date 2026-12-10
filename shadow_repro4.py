#!/usr/bin/env python3
"""shadow_repro4.py — 软复位验证：先按 SDK close() 的同款级联停掉旧 worker 线程，再 re-setup。

源码定案（stream_pipeline_online.py）：setup() 会新建 6 条队列 + 6 条 worker 线程，
旧线程靠动态读 self.<queue> 与新线程抢同一批状态对象，帧流因此卡死。
close() 的停线程法 = 往 audio2motion_queue 放 None，逐级传递到 writer 后各线程退出再 join。

变体：
  v30: B 漂移 150s -> stop -> 软复位 -> start 25s，看帧率恢复与 MAD 轨迹是否回到 fresh 曲线
  v31: B 连续两次软复位（模拟生产轮换），看第二次是否仍健康
用法：python shadow_repro4.py <variant>
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, "/root/shadow_fresh_in")
sys.path.insert(0, "/root/p2work_v17_43")
os.chdir("/root/p2work_v17_43")

from shadow_repro3 import FrameSink, build  # noqa: E402  (build() 是 B 侧)


def mark(msg):
    print(f"STAGE {msg}", flush=True)


def soft_reset(eng):
    """停旧 worker（None 级联 + join）-> 对同一 SDK 对象重新 setup -> 接回 adapter。"""
    sdk = eng._sdk
    if sdk is None:
        raise RuntimeError("no sdk")
    sdk.audio2motion_queue.put(None)
    alive = []
    for t in sdk.thread_list:
        t.join(timeout=15)
        if t.is_alive():
            alive.append(t.name)
    mark(f"soft_reset: old threads alive after join: {alive}")
    kwargs = {}
    if eng.sampling_timesteps is not None:
        kwargs["sampling_timesteps"] = eng.sampling_timesteps
    t0 = time.perf_counter()
    sdk.setup(eng.reference, eng.output_path, **kwargs)
    sdk.writer = eng._adapter
    mark(f"soft_reset: setup done in {time.perf_counter() - t0:.2f}s, "
         f"worker_exception={sdk.worker_exception}")


def buckets(items, t0):
    b = {}
    for t, m, _ in items:
        b.setdefault(int(t - t0), []).append(m)
    return " ".join(f"{k}:{sum(v) / len(v):.1f}" for k, v in sorted(b.items()))


def v30():
    eng, sink = build("v30")
    mark(f"v30 warmup -> {eng.warmup()}")
    mark(f"v30 start -> {eng.start_stream()}")
    t_start = sink.items[0][0] if sink.items else time.perf_counter()
    time.sleep(150.0)
    drift = list(sink.items)
    mark(f"v30 drift frames={len(drift)}")
    if drift:
        mark(f"v30 drift buckets tail: {buckets(drift[-400:], drift[-400][0][0])}")
    eng.stop_stream(); mark("v30 stopped")
    soft_reset(eng)
    n0 = len(sink.items)
    mark(f"v30 restart -> {eng.start_stream()}")
    time.sleep(25.0)
    leg = sink.items[n0:]
    mark(f"v30 after-reset frames={len(leg)}")
    if leg:
        mark(f"v30 after-reset buckets: {buckets(leg, leg[0][0])}")
        mark(f"v30 after-reset min MAD={min(m for _, m, _ in leg):.2f}")
    mark(f"v30 worker_exception={eng._sdk.worker_exception}")
    eng.stop_stream(); eng.close(); mark("v30 DONE")


def v31():
    eng, sink = build("v31")
    mark(f"v31 warmup -> {eng.warmup()}")
    for i in range(2):
        mark(f"v31 cycle{i} start -> {eng.start_stream()}")
        n0 = len(sink.items)
        time.sleep(6.0)
        mark(f"v31 cycle{i} frames={len(sink.items) - n0}")
        eng.stop_stream()
        soft_reset(eng)
    mark(f"v31 final start -> {eng.start_stream()}")
    n0 = len(sink.items)
    time.sleep(8.0)
    mark(f"v31 final frames={len(sink.items) - n0}")
    eng.stop_stream(); eng.close(); mark("v31 DONE")


if __name__ == "__main__":
    {"v30": v30, "v31": v31}[sys.argv[1]]()
