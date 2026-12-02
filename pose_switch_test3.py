#!/usr/bin/env python3
"""真机实验：A 播放期间预热第二个 Ditto 引擎，再测待机切换成本。"""
from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import time
import traceback
import wave
from pathlib import Path

log = logging.getLogger("pose_switch_test2")
FPS = 25
WAIT_TIMEOUT_S = 60.0


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Ditto 双引擎待机预热姿势切换实验")
    p.add_argument("--ref-a", required=True)
    p.add_argument("--ref-b", required=True)
    p.add_argument("--audio", required=True, help="16kHz mono 16-bit PCM WAV")
    p.add_argument("--outdir", required=True)
    p.add_argument("--ditto-root", required=True)
    p.add_argument("--ffmpeg", required=True)
    p.add_argument("--config", default=None, help="配置文件；默认使用 ditto 树 config.yaml")
    return p.parse_args(argv)


def _load_audio(path):
    with wave.open(str(path), "rb") as wf:
        if wf.getframerate() != 16000 or wf.getnchannels() != 1 or wf.getsampwidth() != 2:
            raise ValueError("--audio 必须是 16kHz、单声道、16-bit PCM WAV")
        pcm = wf.readframes(wf.getnframes())
        return pcm, wf.getnframes() / wf.getframerate()


def _config(path, ditto_root):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from livebiz.config import load, resolve
    chosen = path or str(Path(ditto_root) / "config.yaml")
    cfg = load(chosen)
    for key in ("ditto_cfg_pkl_path", "ditto_data_root", "ditto_repo_path"):
        cfg["engine"][key] = resolve(cfg, cfg["engine"][key])
    return cfg, chosen


def _gpu_memory():
    """Return process GPU memory via nvidia-smi; CUDA context/process values are MiB."""
    cmd = ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=True)
        values = []
        for row in proc.stdout.splitlines():
            fields = [part.strip() for part in row.split(",")]
            if len(fields) == 2 and fields[0].isdigit() and int(fields[0]) == __import__("os").getpid():
                try:
                    values.append(float(fields[1]))
                except ValueError:
                    continue
        mib = sum(values)
        return {"value_gb": mib / 1024, "source": "nvidia-smi compute-apps used_memory for this PID, MiB/1024"}
    except Exception as exc:
        return {"value_gb": None, "source": "nvidia-smi unavailable", "error": repr(exc)}


def _session(engine, ref, audio, duration_s, sink, label, *, already_started=False):
    expected = duration_s * FPS
    result = {"ref": str(ref), "path": sink.path, "setup_s": None,
              "first_frame_s": None, "frames": 0, "expected_frames": expected,
              "frame_tolerance": 0.10, "wait_s": None, "wait_timeout_s": WAIT_TIMEOUT_S,
              "mp4_bytes": None, "error": None, "log_tail": []}
    t0 = time.perf_counter()
    try:
        setup_t = time.perf_counter()
        if not already_started:
            if not engine.start_stream():
                raise RuntimeError("start_stream returned False")
        result["setup_s"] = time.perf_counter() - setup_t
        first = engine._adapter.last_frame_at
        if first is None:
            # Stream mode emits silence frames continuously, so capture the first callback.
            deadline = time.perf_counter() + WAIT_TIMEOUT_S
            while first is None and time.perf_counter() < deadline:
                first = engine._adapter.last_frame_at
                time.sleep(0.01)
        if first is None:
            raise TimeoutError("等待首帧超时")
        result["first_frame_s"] = first - t0
        result["wait_s"] = time.perf_counter() - t0
        enqueue_t = time.perf_counter()
        if not engine.enqueue(audio):
            raise RuntimeError("enqueue returned False")
        deadline = time.perf_counter() + WAIT_TIMEOUT_S
        minimum = expected * 0.90
        while time.perf_counter() < deadline:
            frames = sink.count
            if frames >= expected:
                result["wait_stop_reason"] = "expected_frames_reached"
                break
            if frames >= minimum and not engine.is_speaking():
                result["wait_stop_reason"] = "audio_drained_within_tolerance"
                break
            time.sleep(0.02)
        else:
            result["wait_stop_reason"] = "timeout_60s"
        result["wait_s"] = time.perf_counter() - enqueue_t
        result["frames"] = sink.count
        result["within_tolerance"] = abs(result["frames"] - expected) <= expected * 0.10
    except Exception as exc:
        result["error"] = repr(exc)
        result["log_tail"] = traceback.format_exc().splitlines()[-20:]
        log.exception("%s failed", label)
    finally:
        try:
            engine.stop_stream()
        except Exception as exc:
            result["error"] = (result["error"] or "") + " stop_stream: " + repr(exc)
        try:
            sink.close()
        except Exception as exc:
            result["error"] = (result["error"] or "") + " sink.close: " + repr(exc)
        try:
            result["mp4_bytes"] = Path(sink.path).stat().st_size
        except OSError as exc:
            result["mp4_bytes"] = 0
            result["mp4_size_error"] = repr(exc)
        if result["mp4_bytes"] == 0:
            result["empty_mp4_reason"] = result["error"] or "FileSink received no writable frames before close"
        result["frames"] = sink.count
    return result


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    result = {"config": None, "sampling_timesteps": None, "fps": FPS,
              "gpu_mem_gb": None, "gpu_mem": None, "prewarm_b_s": None,
              "switch_cost_s": None, "sessions": {}, "failure_stage": None,
              "error": None, "log_tail": []}
    engines = []
    try:
        audio, duration_s = _load_audio(args.audio)
        result["audio_duration_s"] = duration_s
        result["expected_frames"] = duration_s * FPS
        cfg, config_path = _config(args.config, args.ditto_root)
        result["config"] = config_path
        steps = cfg.get("ditto", {}).get("sampling_timesteps")
        result["sampling_timesteps"] = {
            "value": steps,
            "source": "config" if steps is not None else "pkl default (config has no value)",
        }
        log.info("config=%s ditto.sampling_timesteps=%s", config_path, steps)
        sys.path.insert(0, args.ditto_root)
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from livebiz.ditto_engine import DittoEngine, FileSink

        cfg_a = json.loads(json.dumps(cfg))
        cfg_a["engine"]["ditto_reference_image_path"] = str(args.ref_a)
        sink_a = FileSink(str(outdir / "session_a.flv"), ffmpeg_path=args.ffmpeg)
        engine_a = DittoEngine(cfg_a, sink=sink_a)
        engines.append(engine_a)
        result["failure_stage"] = "session_a"
        result["sessions"]["a"] = _session(engine_a, args.ref_a, audio, duration_s, sink_a, "session_a")
        if result["sessions"]["a"]["error"]:
            raise RuntimeError("session A failed: " + result["sessions"]["a"]["error"])

        # Keep A's engine and SDK alive while B is constructed and warmed.
        result["failure_stage"] = "construct_engine_b"
        cfg_b = json.loads(json.dumps(cfg))
        cfg_b["engine"]["ditto_reference_image_path"] = str(args.ref_b)
        sink_b = FileSink(str(outdir / "session_b.flv"), ffmpeg_path=args.ffmpeg)
        engine_b = DittoEngine(cfg_b, sink=sink_b)
        engines.append(engine_b)
        warm_t = time.perf_counter()
        result["failure_stage"] = "prewarm_engine_b"
        setup_b_t = time.perf_counter()
        if not engine_b.start_stream():
            raise RuntimeError("engine B start_stream returned False")
        result["prewarm_setup_s"] = time.perf_counter() - setup_b_t
        first_deadline = time.perf_counter() + WAIT_TIMEOUT_S
        while engine_b._adapter.last_frame_at is None and time.perf_counter() < first_deadline:
            time.sleep(0.01)
        if engine_b._adapter.last_frame_at is None:
            raise TimeoutError("engine B 等待首帧超时")
        result["prewarm_b_s"] = time.perf_counter() - warm_t
        result["gpu_mem"] = _gpu_memory()
        result["gpu_mem_gb"] = result["gpu_mem"]["value_gb"]
        log.info("B prewarm %.3fs; gpu_mem_gb=%s (%s)", result["prewarm_b_s"],
                 result["gpu_mem_gb"], result["gpu_mem"]["source"])

        result["failure_stage"] = "session_b"
        switch_t = time.perf_counter()
        # Switching means choosing the already-running B output; measure only that action.
        result["switch_action"] = "select prewarmed engine B; no teardown or SDK setup"
        result["switch_cost_s"] = time.perf_counter() - switch_t
        result["sessions"]["b"] = _session(engine_b, args.ref_b, audio, duration_s, sink_b,
                                             "session_b", already_started=True)
        result["failure_stage"] = None
    except Exception as exc:
        result["error"] = repr(exc)
        result["log_tail"] = traceback.format_exc().splitlines()[-30:]
        log.exception("experiment failed at %s", result["failure_stage"])
    finally:
        for engine in reversed(engines):
            try:
                engine.close()
            except Exception:
                log.exception("engine close failed")
        (outdir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return 1 if result["error"] or any(s.get("error") for s in result["sessions"].values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())
