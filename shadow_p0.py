#!/usr/bin/env python3
"""shadow_p0.py — P0 影子补证：100次复位浸泡 / 闲置300s / 双引擎确定性 / 入口停顿帧离散度。

用法：python shadow_p0.py soak|idle300|dual|entryA|entryB
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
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

LINES = [
    "这款面霜质地特别轻薄，吸收快，夏天用也不油腻。",
    "姐妹们看这件外套，肩线很利落，穿上特别显瘦。",
    "嗯，这个问题问得好，我把尺码和发货时间说清楚。",
    "今天直播间专属价，拍下还送一个旅行装，数量不多。",
    "这条裤子弹力很好，蹲下站起来都不会觉得勒。",
    "新进来的朋友先点个关注，等下还有一波福利款。",
    "这个颜色很显白，黄皮姐妹也可以放心试一下。",
    "面料是冰丝的，摸上去凉凉的，夏天穿特别舒服。",
    "库存我看一下啊，中码还有最后十几件了。",
    "这款精华我自己用了三个月，皮肤状态稳定很多。",
    "发货是四十八小时内，偏远地区可能稍微慢一点。",
    "鞋子尺码偏大半码，脚瘦的姐妹可以拍小一码。",
    "这个包容量很大，手机钥匙口红都能装得下。",
    "防晒值是五十倍，日常通勤完全够用了。",
    "这件衬衫不容易皱，洗完挂起来就能直接穿。",
    "敏感肌的姐妹先在耳后试一下，没问题再上脸。",
    "这款洗发水泡沫很细，洗完头发不会干涩打结。",
    "腰头是松紧的，吃饱了也不会觉得勒肚子。",
    "这个口红色号很日常，素颜涂也不会显得突兀。",
    "最后再给大家过一遍价格，错过今天就恢复原价了。",
]


def mark(msg):
    print(f"STAGE {msg}", flush=True)


def mad(a, b):
    return float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean())


def vram():
    try:
        return int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used",
                                   "--format=csv,noheader,nounits"], capture_output=True,
                                  text=True, timeout=5).stdout.strip().splitlines()[0])
    except Exception:
        return -1


class P0Sink(FrameSink):
    def __init__(self, ref):
        super().__init__(ref)
        self.watch = {}
        self.watched = {}

    def write_frame(self, frame, fmt="rgb"):
        idx = len(self.items)
        if idx in self.watch:
            self.watched[idx] = np.asarray(frame).copy()
        super().write_frame(frame, fmt)


def build(side, tag):
    cfg = cfg_for(REFS[side], f"/tmp/p0_out_{tag}")
    sink = P0Sink(load_ref_gray(ENDPOINTS[side]))
    return DittoEngine(cfg, sink=sink), sink, cfg


def wait_count(sink, n, timeout=40.0):
    t0 = time.perf_counter()
    while len(sink.items) < n and time.perf_counter() - t0 < timeout:
        time.sleep(0.01)
    return len(sink.items)


def soak():
    eng, sink, _ = build("B", "soak")
    mark(f"soak warmup -> {eng.warmup()}")
    sdk = eng._sdk
    a2m = getattr(sdk, "audio2motion", None)
    mark(f"soak valid_clip_len={getattr(a2m,'valid_clip_len',None)} "
         f"overlap_v2={getattr(a2m,'overlap_v2',None)} fuse={getattr(a2m,'fuse_length',None)}")
    mark(f"soak baseline vram={vram()} threads={threading.active_count()} "
         f"fds={len(os.listdir('/proc/self/fd'))}")
    ok = 0
    for i in range(100):
        try:
            eng.start_stream()
            time.sleep(3.0)
            eng.stop_stream()
            time.sleep(0.3)
            t0 = time.perf_counter()
            soft_reset(eng)
            dt = time.perf_counter() - t0
            if eng._sdk.worker_exception is not None:
                mark(f"soak cycle{i} worker_exception={eng._sdk.worker_exception}")
                break
            ok += 1
            if i % 10 == 0 or i == 99:
                mark(f"soak cycle{i} reset={dt:.2f}s vram={vram()} "
                     f"threads={threading.active_count()} fds={len(os.listdir('/proc/self/fd'))} "
                     f"frames={len(sink.items)}")
        except Exception as e:
            mark(f"soak cycle{i} FAILED {type(e).__name__}: {e}")
            break
    mark(f"soak done ok={ok}/100 vram={vram()} threads={threading.active_count()} "
         f"fds={len(os.listdir('/proc/self/fd'))}")
    eng.close(); mark("soak DONE")


def leg(eng, sink, tag, target=220, pcm=None):
    n0 = len(sink.items)
    sink.watch[n0 + 123] = True
    mark(f"{tag} start -> {eng.start_stream()} n0={n0}")
    if pcm:
        wait_count(sink, n0 + 112)
        eng.enqueue(pcm)
    got = wait_count(sink, n0 + target)
    mark(f"{tag} frames={got-n0}")
    eng.stop_stream(); time.sleep(1.5)
    return sink.items[n0:n0 + target], sink.watched.get(n0 + 123)


def idle300():
    eng, sink, cfg = build("B", "idle300")
    pcm = build_tts(cfg, False).synthesize(LINES[0]).pcm
    mark(f"idle300 warmup -> {eng.warmup()}")
    fresh, _ = leg(eng, sink, "idle300 fresh", pcm=pcm)
    eng.start_stream(); time.sleep(45.0); eng.stop_stream(); time.sleep(1.5)
    soft_reset(eng)
    mark("idle300 sleeping 300s")
    time.sleep(300.0)
    after, _ = leg(eng, sink, "idle300 after300", pcm=pcm)
    n = min(len(fresh), len(after))
    pair = [mad(fresh[i][2], after[i][2]) for i in range(n)]
    mark(f"idle300 compare n={n} mean={np.mean(pair):.3f} max={np.max(pair):.3f} "
         f"i100={pair[100]:.3f} i123={pair[123]:.3f} i124={pair[124]:.3f} i160={pair[160]:.3f}")
    eng.close(); mark("idle300 DONE")


def dual_legs(eng, sink, side, live_tag):
    legs, fulls = [], []
    for i in range(5):
        if i:
            soft_reset(eng)
        items, full = leg(eng, sink, f"dual {side} leg{i} ({live_tag} live)", target=160)
        legs.append(items); fulls.append(full)
    for i in range(1, 5):
        n = min(len(legs[0]), len(legs[i]))
        pair = [mad(legs[0][j][2], legs[i][j][2]) for j in range(n)]
        fmad = mad(fulls[0], fulls[i]) if fulls[0] is not None and fulls[i] is not None else -1
        mark(f"dual {side} leg0-vs-leg{i} small mean={np.mean(pair):.3f} max={np.max(pair):.3f} "
             f"i123={pair[123]:.3f} fullcolor123={fmad:.3f} shape={None if fulls[i] is None else fulls[i].shape}")


def dual():
    a, asink, _ = build("A", "dualA")
    b, bsink, _ = build("B", "dualB")
    mark(f"dual warmup A={a.warmup()} B={b.warmup()} vram={vram()}")
    mark(f"dual A live start -> {a.start_stream()}")
    time.sleep(3.0)
    dual_legs(b, bsink, "B", "A")
    a.stop_stream(); time.sleep(1.5); soft_reset(a)
    mark(f"dual B live start -> {b.start_stream()}")
    time.sleep(3.0)
    dual_legs(a, asink, "A", "B")
    b.stop_stream()
    mark(f"dual done vram={vram()}")
    a.close(); b.close(); mark("dual DONE")


def entry(side):
    eng, sink, cfg = build(side, f"entry{side}")
    tts = build_tts(cfg, False)
    pcms = [tts.synthesize(t).pcm for t in LINES]
    mark(f"entry{side} lines={len(pcms)} warmup -> {eng.warmup()}")
    eng.start_stream()
    time.sleep(5.0)
    samples = []
    for i, pcm in enumerate(pcms):
        eng.enqueue(pcm)
        t0 = time.perf_counter()
        while eng.is_speaking() and time.perf_counter() - t0 < 40:
            time.sleep(0.05)
        time.sleep(1.2)
        samples.append(sink.items[-1][2].copy())
        mark(f"entry{side} sample{i} frames={len(sink.items)}")
    eng.stop_stream()
    arr = np.stack(samples)
    np.save(f"/root/shadow_fresh_out/p0_entry_{side}.npy", arr)
    d = np.zeros((len(samples), len(samples)))
    for i in range(len(samples)):
        for j in range(len(samples)):
            d[i, j] = mad(samples[i], samples[j])
    medoid = int(np.argmin(d.sum(axis=1)))
    dists = d[medoid]
    mark(f"entry{side} medoid={medoid} dist median={np.median(dists):.2f} "
         f"p90={np.percentile(dists,90):.2f} max={dists.max():.2f} "
         f"frac<=1.6={np.mean(dists<=1.6):.2f} frac<=2.0={np.mean(dists<=2.0):.2f} "
         f"frac<=2.5={np.mean(dists<=2.5):.2f}")
    mark(f"entry{side} dists=" + ",".join(f"{x:.2f}" for x in dists))
    # 3 档多入口粗估：贪心选 3 个中心，看每样本到最近中心距离
    centers = [medoid]
    while len(centers) < 3:
        nearest = d[centers].min(axis=0)
        centers.append(int(np.argmax(nearest)))
    near = d[centers].min(axis=0)
    mark(f"entry{side} 3centers={centers} nearest median={np.median(near):.2f} "
         f"p90={np.percentile(near,90):.2f} max={near.max():.2f} frac<=2.0={np.mean(near<=2.0):.2f}")
    eng.close(); mark(f"entry{side} DONE")


if __name__ == "__main__":
    v = sys.argv[1]
    if v == "soak":
        soak()
    elif v == "idle300":
        idle300()
    elif v == "dual":
        dual()
    elif v in ("entryA", "entryB"):
        entry(v[-1])
