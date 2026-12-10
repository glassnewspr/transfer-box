#!/usr/bin/env python3
"""shadow_fresh.py — 56C fresh standby 影子实测（机器上跑，不接直播 sink，不改任何现行文件）。

测三件事：
  lifecycle : 全新引擎 close->构造->warmup(setup)->start_stream->首帧->early-ready 的分段时间
  pause     : fresh ready 后 stop_stream 暂停 X 秒 -> start_stream 恢复，首帧与重新 ready 的情况
  contention: A 引擎静音流期间后台跑 B 的完整 lifecycle，A 的帧间隔抖动/掉帧

early-ready 口径与历次真接缝量测一致：270x480 灰度 MAD <= 2.0、连续 3 帧；
参照 = phase56c 的 fresh 早期端点图 endA_early.jpg / endB_early.jpg。

用法（在 /root/p2work_v17_43 下，用 ditto 解释器）：
  python shadow_fresh.py lifecycle --side A --reps 15 --out /root/shadow_fresh_out
  python shadow_fresh.py pause --side B --pauses 0,30,120,300 --reps 3 --out /root/shadow_fresh_out
  python shadow_fresh.py contention --out /root/shadow_fresh_out
结果逐行 JSON 追加到 <out>/results.jsonl；每周期另存帧 MAD 序列到 <out>/series_<tag>.json。
碰到异常：把错误写进结果行（error 字段）后继续下一周期，不许静默跳过。
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import threading
import time

WORKDIR = "/root/p2work_v17_43"
sys.path.insert(0, WORKDIR)
os.chdir(WORKDIR)

import numpy as np  # noqa: E402

from livebiz import config as config_mod  # noqa: E402
from livebiz.ditto_engine import DittoEngine, FrameSink  # noqa: E402

W, H = 270, 480
GATE_MAD = 2.0
GATE_FRAMES = 3
READY_WAIT_S = 25.0

REFS = {
    "A": "/root/ref_closed.jpg",
    "B": "/root/p2work_v17_43/data/poses/pose_b.jpg",
}
ENDPOINTS = {
    "A": "/root/shadow_fresh_in/endA_early.jpg",
    "B": "/root/shadow_fresh_in/endB_early.jpg",
}


def to_gray270(frame):
    import cv2

    arr = np.asarray(frame)
    if arr.ndim == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY) if arr.shape[2] >= 3 else arr[..., 0]
    return cv2.resize(arr, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)


def load_ref_gray(path):
    import cv2

    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)


class CaptureSink(FrameSink):
    """只量测：逐帧记 (perf_counter, MAD vs endpoint)。"""

    def __init__(self, ref_gray):
        self.ref = ref_gray
        self.frames = []  # list[(t, mad)]
        self._lock = threading.Lock()

    def write_frame(self, frame, fmt="rgb"):
        now = time.perf_counter()
        try:
            mad = float(np.abs(to_gray270(frame) - self.ref).mean())
        except Exception:
            mad = float("nan")
        with self._lock:
            self.frames.append((now, mad))

    def snapshot(self):
        with self._lock:
            return list(self.frames)

    def close(self):
        pass


class VramSampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.samples = []  # (perf_counter, used_mb)
        self._stop = threading.Event()

    def run(self):
        while not self._stop.is_set():
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=5,
                ).stdout.strip().splitlines()
                self.samples.append((time.perf_counter(), int(out[0])))
            except Exception:
                pass
            self._stop.wait(0.5)

    def stop(self):
        self._stop.set()

    def at(self, t):
        """返回最接近 t 的采样值（MB），无采样返回 None。"""
        if not self.samples:
            return None
        return min(self.samples, key=lambda s: abs(s[0] - t))[1]


def cfg_for(ref, output_path):
    cfg = config_mod.load("config.yaml")
    out = copy.deepcopy(cfg)
    out["engine"]["ditto_reference_image_path"] = ref
    out["engine"]["ditto_output_path"] = output_path
    return out


def wait_ready(sink, t_start, timeout=READY_WAIT_S):
    """等 3 连续帧 MAD<=2.0。返回 (t_ready 或 None, 已等秒数)。"""
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        frames = sink.snapshot()
        run = 0
        for t, mad in frames:
            run = run + 1 if mad <= GATE_MAD else 0
            if run >= GATE_FRAMES:
                return t, t - t_start
        time.sleep(0.1)
    return None, timeout


def build_engine(side, tag):
    sink = CaptureSink(load_ref_gray(ENDPOINTS[side]))
    eng = DittoEngine(cfg_for(REFS[side], f"/tmp/shadow_out_{tag}"), sink=sink)
    return eng, sink


def one_lifecycle(side, idx, outdir, vram):
    rec = {"kind": "lifecycle", "side": side, "idx": idx}
    eng = None
    try:
        t0 = time.perf_counter()
        eng, sink = build_engine(side, f"lc{side}{idx}")
        rec["t_construct"] = time.perf_counter() - t0
        rec["vram_after_construct"] = vram.at(time.perf_counter())
        ok = eng.warmup()
        rec["t_warmup"] = time.perf_counter() - t0 - rec["t_construct"]
        rec["warmup_ok"] = bool(ok)
        rec["vram_after_warmup"] = vram.at(time.perf_counter())
        if not ok:
            rec["error"] = "warmup returned False"
            return rec
        t_start_call = time.perf_counter()
        rec["start_ok"] = bool(eng.start_stream())
        frames = []
        deadline = time.perf_counter() + 3.0
        while time.perf_counter() < deadline:
            frames = sink.snapshot()
            if frames:
                break
            time.sleep(0.05)
        if frames:
            rec["t_first_frame_from_construct"] = frames[0][0] - t0
            rec["t_first_frame_from_start"] = frames[0][0] - t_start_call
            rec["mad_first_frame"] = round(frames[0][1], 3)
        t_ready, waited = wait_ready(sink, t0)
        rec["t_ready_from_construct"] = (t_ready - t0) if t_ready else None
        rec["t_ready_from_start"] = (t_ready - t_start_call) if t_ready else None
        series = [(round(t - t0, 3), round(m, 2)) for t, m in sink.snapshot()]
        with open(os.path.join(outdir, f"series_lc_{side}_{idx}.json"), "w") as f:
            json.dump(series, f)
        if series:
            early = [m for t_rel, m in series if t_rel <= 15.0]
            rec["mad_min_15s"] = round(min(early), 3) if early else None
            rec["frames_seen"] = len(series)
        t_stop0 = time.perf_counter()
        eng.stop_stream()
        rec["t_stop"] = time.perf_counter() - t_stop0
    except Exception as e:  # noqa: BLE001
        rec["error"] = f"{type(e).__name__}: {e}"
    finally:
        if eng is not None:
            try:
                t_c0 = time.perf_counter()
                eng.close()
                rec["t_close"] = time.perf_counter() - t_c0
            except Exception as e:  # noqa: BLE001
                rec["close_error"] = f"{type(e).__name__}: {e}"
        time.sleep(2.0)
        rec["vram_after_close_2s"] = vram.at(time.perf_counter())
    return rec


def one_pause(side, pause_s, idx, outdir, vram):
    rec = {"kind": "pause", "side": side, "pause_s": pause_s, "idx": idx}
    eng = None
    try:
        t0 = time.perf_counter()
        eng, sink = build_engine(side, f"pz{side}{pause_s}_{idx}")
        if not eng.warmup():
            rec["error"] = "warmup returned False"
            return rec
        eng.start_stream()
        t_ready, _ = wait_ready(sink, t0)
        rec["fresh_ready"] = t_ready is not None
        if t_ready is None:
            rec["error"] = "fresh build never became ready"
            return rec
        n_before = len(sink.snapshot())
        eng.stop_stream()
        rec["t_pause_begin"] = time.perf_counter() - t0
        time.sleep(pause_s)
        t_resume_call = time.perf_counter()
        rec["resume_start_ok"] = bool(eng.start_stream())
        # 恢复后帧从 n_before 之后数
        deadline = time.perf_counter() + READY_WAIT_S
        resume_frames = []
        while time.perf_counter() < deadline:
            allf = sink.snapshot()
            resume_frames = allf[n_before:]
            if len(resume_frames) >= GATE_FRAMES:
                run = 0
                done = False
                for t, mad in resume_frames:
                    run = run + 1 if mad <= GATE_MAD else 0
                    if run >= GATE_FRAMES:
                        rec["t_reready_from_resume"] = t - t_resume_call
                        done = True
                        break
                if done:
                    break
            time.sleep(0.1)
        if resume_frames:
            rec["t_first_frame_from_resume"] = resume_frames[0][0] - t_resume_call
            rec["mad_resume_first5"] = [round(m, 2) for _, m in resume_frames[:5]]
        if "t_reready_from_resume" not in rec:
            rec["t_reready_from_resume"] = None
        series = [(round(t - t0, 3), round(m, 2)) for t, m in sink.snapshot()]
        with open(os.path.join(outdir, f"series_pz_{side}_{pause_s}_{idx}.json"), "w") as f:
            json.dump(series, f)
    except Exception as e:  # noqa: BLE001
        rec["error"] = f"{type(e).__name__}: {e}"
    finally:
        if eng is not None:
            try:
                eng.close()
            except Exception as e:  # noqa: BLE001
                rec["close_error"] = f"{type(e).__name__}: {e}"
        time.sleep(2.0)
    return rec


def contention(outdir, vram):
    rec = {"kind": "contention"}
    eng_a = eng_b = None
    try:
        eng_a, sink_a = build_engine("A", "ctA")
        if not eng_a.warmup():
            rec["error"] = "A warmup False"
            return rec
        eng_a.start_stream()
        t_ready, _ = wait_ready(sink_a, time.perf_counter())
        rec["a_ready"] = t_ready is not None
        base0 = time.perf_counter()
        time.sleep(30.0)
        base_frames = [t for t, _ in sink_a.snapshot() if base0 <= t]
        rec["baseline_frames"] = len(base_frames)
        # B lifecycle 与 A 流并行
        t_b0 = time.perf_counter()
        eng_b, sink_b = build_engine("B", "ctB")
        rec["b_construct_during"] = time.perf_counter() - t_b0
        ok_b = eng_b.warmup()
        rec["b_warmup_ok"] = bool(ok_b)
        if ok_b:
            eng_b.start_stream()
            t_rb, _ = wait_ready(sink_b, t_b0)
            rec["b_ready_during"] = (t_rb - t_b0) if t_rb else None
        during_frames = [t for t, _ in sink_a.snapshot() if t_b0 <= t]
        rec["during_frames"] = len(during_frames)

        def gap_stats(ts):
            if len(ts) < 3:
                return {"n": len(ts)}
            iv = [round((b - a) * 1000, 1) for a, b in zip(ts, ts[1:])]
            return {
                "n": len(iv),
                "mean_ms": round(sum(iv) / len(iv), 1),
                "p95_ms": round(sorted(iv)[int(len(iv) * 0.95)], 1),
                "max_ms": max(iv),
                "over80ms": sum(1 for x in iv if x > 80),
                "over120ms": sum(1 for x in iv if x > 120),
            }

        rec["a_gaps_baseline"] = gap_stats(base_frames)
        rec["a_gaps_during_b"] = gap_stats(during_frames)
    except Exception as e:  # noqa: BLE001
        rec["error"] = f"{type(e).__name__}: {e}"
    finally:
        for e in (eng_b, eng_a):
            if e is not None:
                try:
                    e.close()
                except Exception:
                    pass
        time.sleep(2.0)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["lifecycle", "pause", "contention"])
    ap.add_argument("--side", default="A")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--pauses", default="0,30,120,300")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    vram = VramSampler()
    vram.start()
    time.sleep(1.0)
    results_path = os.path.join(args.out, "results.jsonl")

    def emit(rec):
        rec["wall_time"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(results_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec)[:300], flush=True)

    try:
        if args.phase == "lifecycle":
            for i in range(args.reps):
                emit(one_lifecycle(args.side, i, args.out, vram))
        elif args.phase == "pause":
            for p in [float(x) for x in args.pauses.split(",")]:
                for i in range(args.reps):
                    emit(one_pause(args.side, p, i, args.out, vram))
        else:
            emit(contention(args.out, vram))
    finally:
        vram.stop()
    print("PHASE DONE", args.phase, args.side, flush=True)


if __name__ == "__main__":
    main()
