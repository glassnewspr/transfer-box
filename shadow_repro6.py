#!/usr/bin/env python3
"""shadow_repro6.py — 软复位后的逐帧可重复性（带真实语音、按生产接缝帧号）。

每侧一个进程：
  fresh 腿：start -> 第 112 帧入队固定 TTS 语音（模拟 commit_lead 0.45s）-> 收满约 300 帧
  漂移：不复位再流 75 秒
  软复位后重复同一条腿
对比 fresh vs reset 同帧号 MAD（尤其接缝帧 123/124 附近），并报两腿对相位端点的 MAD。
用法：python shadow_repro6.py A|B
"""
from __future__ import annotations

import faulthandler
import json
import os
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

TEXT = "这款面霜的质地非常轻薄，吸收特别快，夏天用也不会觉得油腻，今天直播间还有专属优惠。"
COMMIT_FRAME = 112
TARGET_FRAMES = 300
IDX = [0, 25, 50, 75, 100, 110, 112, 120, 123, 124, 130, 140, 160, 200, 250]


def mark(msg):
    print(f"STAGE {msg}", flush=True)


def wait_count(sink, n, timeout=30.0):
    t0 = time.perf_counter()
    while len(sink.items) < n and time.perf_counter() - t0 < timeout:
        time.sleep(0.01)
    return len(sink.items)


def run_leg(eng, sink, pcm, tag):
    n0 = len(sink.items)
    mark(f"{tag} start -> {eng.start_stream()} n0={n0}")
    got = wait_count(sink, n0 + COMMIT_FRAME, timeout=30)
    mark(f"{tag} commit at frames={got - n0} enqueue={eng.enqueue(pcm)}")
    got = wait_count(sink, n0 + TARGET_FRAMES, timeout=30)
    mark(f"{tag} leg frames={got - n0}")
    eng.stop_stream()
    time.sleep(1.5)  # 让管线尾巴吐完，下一腿从干净计数开始
    return sink.items[n0:n0 + TARGET_FRAMES]


def mad(a, b):
    return float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean())


def main(side):
    faulthandler.dump_traceback_later(420, repeat=False)
    cfg = cfg_for(REFS[side], f"/tmp/repro6_out_{side}")
    tts = build_tts(cfg, False)
    utt = tts.synthesize(TEXT)
    mark(f"{side} tts pcm_bytes={len(utt.pcm)} duration={utt.duration_s:.2f}s")
    sink = FrameSink(load_ref_gray(ENDPOINTS[side]))
    eng = DittoEngine(cfg, sink=sink)
    mark(f"{side} warmup -> {eng.warmup()}")

    fresh = run_leg(eng, sink, utt.pcm, f"{side} fresh")

    mark(f"{side} drift start -> {eng.start_stream()}")
    time.sleep(75.0)
    eng.stop_stream()
    time.sleep(1.5)
    mark(f"{side} drift done total_frames={len(sink.items)}")
    soft_reset(eng)

    reset = run_leg(eng, sink, utt.pcm, f"{side} reset")

    n = min(len(fresh), len(reset))
    pair = [mad(fresh[i][2], reset[i][2]) for i in range(n)]
    mark(f"{side} compare n={n} fresh-vs-reset MAD mean0-200={np.mean(pair[:200]):.3f} "
         f"max0-200={np.max(pair[:200]):.3f} mean100-140={np.mean(pair[100:141]):.3f} "
         f"max100-140={np.max(pair[100:141]):.3f}")
    for i in IDX:
        if i < n:
            mark(f"{side} idx{i} pairMAD={pair[i]:.3f} freshEndMAD={fresh[i][1]:.2f} "
                 f"resetEndMAD={reset[i][1]:.2f} freshT={fresh[i][0]-fresh[0][0]:.2f} "
                 f"resetT={reset[i][0]-reset[0][0]:.2f}")
    if n > 140:
        # 接缝帧 123 的最佳对齐偏移（reset 123 对 fresh 113..133）
        cands = [(j, mad(fresh[j][2], reset[123][2])) for j in range(113, 134)]
        best = min(cands, key=lambda x: x[1])
        mark(f"{side} seam123 best fresh idx={best[0]} MAD={best[1]:.3f} same-idx MAD={pair[123]:.3f}")
    out = {
        "side": side, "n": n, "pair_mad": [round(x, 3) for x in pair],
        "fresh_endpoint_mad": [round(x[1], 3) for x in fresh[:n]],
        "reset_endpoint_mad": [round(x[1], 3) for x in reset[:n]],
    }
    with open(f"/root/shadow_fresh_out/repro6_{side}.json", "w") as f:
        json.dump(out, f)
    eng.stop_stream(); eng.close(); mark(f"{side} DONE")


if __name__ == "__main__":
    main(sys.argv[1])
