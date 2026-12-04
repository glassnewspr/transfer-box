#!/usr/bin/env python3
"""TASK55H machine probes. Does not read any deployment config file."""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

_parents = Path(__file__).resolve().parents
ROOT = _parents[min(3, len(_parents) - 1)]
TREE = Path(os.environ.get("PROBE_TREE", str(ROOT / "p2_biz_v17")))
REF = "/root/ref_closed.jpg"
WAV = os.environ.get("PROBE_WAV", "/root/mouth_A.wav")
TIMESTEPS = 30
FADE_MS = 0
THRESHOLD = 2.5
SAMPLE_RATE = 16000
CHUNK_STEP = 3200
FPS = 25
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("probe55h")


class Sink:
    def __init__(self, gate=None):
        self.gate = gate
        self.frames = 0
        self.first_at = None
        self.last_rms = None
        self.last_frame_at = None
        self.diffs = []
        self.errors = []

    def write_frame(self, frame, fmt="rgb"):
        now = time.monotonic()
        if self.first_at is None:
            self.first_at = now
        self.frames += 1
        arr = np.asarray(frame, dtype=np.float32)
        self.last_rms = float(np.sqrt(np.mean(np.square(arr)))) if arr.size else 0.0
        self.last_frame_at = now
        if self.gate is not None:
            try:
                self.gate.update(frame)
                self.diffs.append(float(self.gate.diff))
            except Exception as exc:  # observation must not break inference
                self.errors.append(f"gate: {exc!r}")
                self.diffs.append(None)

    def close(self):
        pass


class FakeSDK:
    def __init__(self):
        self.writer = None
        self.frame = np.zeros((176, 312, 3), dtype=np.uint8)

    def setup(self, reference, output, **kwargs):
        if Path(reference).exists():
            from PIL import Image
            self.frame = np.asarray(Image.open(reference).convert("RGB"))

    def run_chunk(self, chunk, chunksize):
        if self.writer:
            for _ in range(5):
                self.writer(self.frame, fmt="rgb")

    def close(self):
        pass


def engine_cfg(ref=REF, pacing=True):
    return {
        "engine": {
            "ditto_cfg_pkl_path": "/root/ditto-talkinghead/checkpoints/ditto_cfg/v0.4_hubert_cfg_trt_online.pkl",
            "ditto_data_root": "/root/ditto-talkinghead/checkpoints/ditto_trt_Ampere_Plus",
            "ditto_repo_path": "/root/ditto-talkinghead",
            "ditto_reference_image_path": ref,
            "ditto_output_path": "/root/p2work_v16/data/ditto/output.mp4",
            "ditto_interrupt_mode": "fast_flush",
            "ditto_pacing_enabled": pacing,
            "ditto_stream_mode": True,
        },
        "ditto": {"sampling_timesteps": TIMESTEPS, "utterance_fade_out_ms": FADE_MS},
    }


def make_engine(args, sink=None, ref=REF):
    if not args.fake and not Path(ref).is_file():
        raise RuntimeError(f"reference image missing: {ref}")
    sys.path.insert(0, str(TREE))
    from livebiz.ditto_engine import DittoEngine, to_pcm16k
    engine = DittoEngine(engine_cfg(ref, not args.fake),
                         sdk_factory=FakeSDK if args.fake else None,
                         sink=sink or Sink(), tts=None)
    return engine, to_pcm16k


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def timed_enqueue(engine, pcm, seconds, rate):
    end = time.monotonic() + seconds
    next_at = time.monotonic()
    step = CHUNK_STEP
    block = pcm[:step] if len(pcm) else np.zeros(step, dtype=np.float32)
    while time.monotonic() < end:
        if rate is not None:
            engine.enqueue(block)
            next_at += 1.0 / rate
            time.sleep(max(0.0, min(next_at - time.monotonic(), end - time.monotonic())))
        else:
            time.sleep(min(0.1, end - time.monotonic()))


def run_q1(args, out):
    rows, errors = [], []
    for idle in (10, 60):
        gate = None
        if not args.fake and Path(REF).is_file():
            sys.path.insert(0, str(TREE))
            from livebiz.settle_gate import SettleGate
            gate = SettleGate(REF, THRESHOLD, 3, 2.0, True)
        sink = Sink(gate)
        engine, _ = make_engine(args, sink)
        try:
            if not engine.warmup():
                raise RuntimeError("warmup failed")
            engine.stop_stream()
            time.sleep(args.scale * idle)
            t0 = time.monotonic()
            ok = engine.start_stream()
            deadline = time.monotonic() + args.scale * 15
            while sink.first_at is None and time.monotonic() < deadline:
                time.sleep(0.01)
            rows.append({"test": f"idle_{idle}s", "start_ok": ok,
                         "first_frame_ms": round((sink.first_at - t0) * 1000, 2) if sink.first_at else None,
                         "first_frame_diff": None if gate is None else round(gate.diff, 3), "frames": sink.frames,
                         "errors": sink.errors})
        except Exception as exc:
            errors.append(f"idle_{idle}s: {exc!r}")
            rows.append({"test": f"idle_{idle}s", "error": repr(exc)})
        finally:
            engine.close()
    for label, rate in (("1_chunk_s", 1), ("1_chunk_5s", 0.2), ("no_feed", None)):
        gate = None
        if not args.fake and Path(REF).is_file():
            sys.path.insert(0, str(TREE))
            from livebiz.settle_gate import SettleGate
            gate = SettleGate(REF, THRESHOLD, 3, 2.0, True)
        sink = Sink(gate)
        engine, _ = make_engine(args, sink)
        try:
            engine.warmup()
            engine.start_stream()
            timed_enqueue(engine, np.ones(SAMPLE_RATE, dtype=np.float32) * 0.08,
                          args.scale * 60, rate)
            before = sink.frames
            ok = engine.enqueue(np.ones(SAMPLE_RATE, dtype=np.float32) * 0.12)
            time.sleep(args.scale * 2)
            speech_diff = sink.diffs[before] if len(sink.diffs) > before else None
            rows.append({"test": label, "rate_chunks_s": rate, "speech_enqueue_ok": ok,
                         "speech_first_frame_diff": speech_diff, "speech_new_frames": sink.frames - before,
                         "errors": sink.errors})
        except Exception as exc:
            errors.append(f"{label}: {exc!r}")
            rows.append({"test": label, "error": repr(exc)})
        finally:
            engine.close()
    write_json(out / "q1_summary.json", {"rows": rows, "errors": errors,
                                        "note": "Diff unavailable without image/production frame reference measurement."})


def gpu_snapshot():
    try:
        raw = subprocess.check_output([
            "nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"
        ], text=True, timeout=5)
        return [{"memory_used_mib": int(line.split(",")[0].strip()),
                 "utilization_pct": int(line.split(",")[1].strip())}
                for line in raw.splitlines() if line.strip()]
    except Exception as exc:
        return {"error": repr(exc)}


def run_q2(args, out):
    rows = []
    for name, count, rates in (("single_full", 1, [None]),
                               ("dual_full", 2, [None, None]),
                               ("dual_active_standby", 2, [None, args.low_rate])):
        engines, sinks = [], []
        try:
            for _ in range(count):
                sink = Sink()
                engine, _ = make_engine(args, sink)
                if not engine.warmup():
                    raise RuntimeError("warmup failed")
                engine.start_stream()
                engines.append(engine)
                sinks.append(sink)
            t0 = time.monotonic()
            snapshots = []
            until = t0 + args.scale * 60
            next_sample = t0
            next_feed = [t0 for _ in rates]
            while time.monotonic() < until:
                now = time.monotonic()
                for idx, rate in enumerate(rates):
                    interval = 0.2 if rate is None else 1.0 / rate
                    if now >= next_feed[idx]:
                        engines[idx].enqueue(np.ones(CHUNK_STEP, dtype=np.float32) * 0.08)
                        next_feed[idx] = now + interval
                if time.monotonic() >= next_sample:
                    snapshots.append({"t_s": round(time.monotonic() - t0, 2), "gpu": gpu_snapshot()})
                    next_sample += 1
                time.sleep(0.01 if args.fake else 0.02)
            elapsed = time.monotonic() - t0
            frames = [s.frames for s in sinks]
            rows.append({"shape": name, "elapsed_s": round(elapsed, 2), "frames": frames,
                         "rtf": [round(n / FPS / elapsed, 3) for n in frames], "gpu_samples": snapshots})
        except Exception as exc:
            rows.append({"shape": name, "error": repr(exc)})
        finally:
            for engine in engines:
                engine.close()
    write_json(out / "q2_summary.json", {"rows": rows, "gpu_probe": "nvidia-smi"})


def run_q3(args, out):
    sys.path.insert(0, str(TREE))
    from livebiz.settle_gate import SettleGate
    if not args.fake and not Path(REF).is_file():
        raise RuntimeError(f"reference image missing: {REF}")
    gate = SettleGate(REF if not args.fake else np.zeros((176, 312), dtype=np.uint8), THRESHOLD, 3, 2.0, True)
    sink = Sink(gate)
    engine, _ = make_engine(args, sink)
    samples = []
    try:
        if not engine.warmup():
            raise RuntimeError("warmup failed")
        time.sleep(args.scale * 60)
        t0 = time.monotonic()
        if not engine.start_stream():
            raise RuntimeError("start_stream failed")
        deadline = t0 + args.scale * 30
        while time.monotonic() < deadline:
            now = time.monotonic()
            diff = gate.diff
            samples.append((round((now - t0) * 1000), "silence",
                            "" if not math.isfinite(diff) else round(diff, 3), sink.frames))
            time.sleep(args.scale * 0.1 if args.scale < 1 else 0.1)
    finally:
        engine.close()
    with (out / "q3_curve.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["t_ms", "phase", "diff", "frames_out"]); w.writerows(samples)
    write_json(out / "q3_summary.json", {"samples": len(samples), "frames_out": sink.frames,
                                        "gate_errors": sink.errors, "csv": "q3_curve.csv"})


def run_q4(args, out):
    if not args.fake and not Path(WAV).is_file():
        raise RuntimeError(f"speech wav missing: {WAV}")
    gate = None
    if not args.fake and Path(REF).is_file():
        sys.path.insert(0, str(TREE))
        from livebiz.settle_gate import SettleGate
        gate = SettleGate(REF, THRESHOLD, 3, 2.0, True)
    sink = Sink(gate)
    engine, to_pcm16k = make_engine(args, sink)
    rows = []
    try:
        if not engine.warmup() or not engine.start_stream():
            raise RuntimeError("warmup/start_stream failed")
        pcm = np.ones(SAMPLE_RATE * 2, dtype=np.float32) * 0.15 if args.fake else to_pcm16k(WAV)
        known_s = len(pcm) / SAMPLE_RATE
        engine.enqueue(pcm)
        t0 = time.monotonic()
        false_at = None
        speech_end_at = None
        calm = 0
        was_speaking = None
        deadline = t0 + args.scale * (known_s + 20)
        while time.monotonic() < deadline:
            now = time.monotonic()
            speaking = engine.is_speaking()
            if was_speaking and not speaking and false_at is None:
                false_at = now
            was_speaking = speaking
            diff = gate.diff if gate is not None else None
            # Speech-end proxy: gate diff (mouth motion vs still) back under
            # threshold for 3 consecutive samples after having been above it.
            if diff is not None and math.isfinite(diff):
                if diff < THRESHOLD:
                    calm += 1
                    if calm >= 3 and speech_end_at is None and sink.frames > 10:
                        speech_end_at = now
                else:
                    calm = 0
            rows.append([round((now - t0) * 1000), int(speaking), sink.frames,
                         "" if diff is None or not math.isfinite(diff) else round(diff, 3)])
            if false_at is not None and speech_end_at is not None:
                break
            if false_at is not None and now - false_at > args.scale * 3:
                break
            time.sleep(args.scale * 0.05 if args.scale < 1 else 0.05)
    finally:
        engine.close()
    with (out / "q4_trace.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["t_ms", "is_speaking", "frames_out", "gate_diff"]); w.writerows(rows)
    delta = None if false_at is None or speech_end_at is None else round((false_at - (speech_end_at + 0.6)) * 1000, 2)
    write_json(out / "q4_summary.json", {"known_speech_s": round(known_s, 3),
                                        "is_speaking_false_ms": None if false_at is None else round((false_at-t0)*1000, 2),
                                        "speech_end_gate_ms": None if speech_end_at is None else round((speech_end_at-t0)*1000, 2),
                                        "delta_vs_speech_end_plus_600ms": delta,
                                        "frames_out": sink.frames, "errors": sink.errors,
                                        "csv": "q4_trace.csv"})


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", nargs="?", choices=("q1", "q2", "q3", "q4"))
    p.add_argument("--smoke-all", action="store_true", help="run all probes using stubs")
    p.add_argument("--out-dir", default=".")
    p.add_argument("--fake", action="store_true", help="use local SDK stub; never tests GPU behavior")
    p.add_argument("--scale", type=float, default=1.0, help="duration multiplier; use <1 only for smoke")
    p.add_argument("--low-rate", type=float, default=1.0, help="Q2 standby chunks per second")
    args = p.parse_args(argv)
    if args.scale <= 0 or args.low_rate <= 0:
        p.error("--scale and --low-rate must be positive")
    out = Path(args.out_dir).resolve(); out.mkdir(parents=True, exist_ok=True)
    if args.smoke_all:
        args.fake = True
        args.scale = min(args.scale, 0.005)
        commands = ("q1", "q2", "q3", "q4")
    elif args.command:
        commands = (args.command,)
    else:
        p.error("provide q1/q2/q3/q4 or --smoke-all")
    try:
        for command in commands:
            {"q1": run_q1, "q2": run_q2, "q3": run_q3, "q4": run_q4}[command](args, out)
    except Exception as exc:
        log.exception("probe aborted")
        write_json(out / f"{command}_error.json", {"error": repr(exc)})
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
