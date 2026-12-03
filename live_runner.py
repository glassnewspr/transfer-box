#!/usr/bin/env python3
"""Live runner; --fake exercises the actual scheduler/engine/output chain offline."""
from __future__ import annotations

import argparse
import json
import os
import logging
import time
from pathlib import Path

import numpy as np

from livebiz import config as config_mod
from livebiz.logsetup import setup as setup_log
from livebiz.brain import Brain
from livebiz.ditto_engine import DittoEngine, FileSink
from livebiz.pose_engine import PoseRotateEngine
from livebiz.hls_sink import HLSSink
from livebiz.gesture_mux import GestureMux
from livebiz.events import DanmakuEvent
from livebiz.platforms_stream import build_rtmp_url, get_preset
from livebiz.rtmp_sink import RTMPSink
from livebiz.scheduler import Scheduler
from livebiz.script_loop import ScriptLoop, load_script
from livebiz.simulator import SimulatorSource
from livebiz.tts_pipeline import TTSPipeline

log = logging.getLogger("livebiz.live_runner")


class FakeStreamSDK:
    """Deterministic fake SDK with a configurable one-time warmup prefix."""
    def __init__(self, warmup_samples=0):
        self.writer = None
        self.chunks = 0
        self.warmup_samples = int(warmup_samples)
        self.samples_seen = 0

    def setup(self, reference, output):
        self.reference, self.output = reference, output

    def run_chunk(self, chunk, chunksize):
        self.chunks += 1
        n = len(chunk)
        warming = self.samples_seen < self.warmup_samples
        self.samples_seen += n
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        frame[:] = (240, 32, 32) if warming else (32, 160, 224)
        if self.writer:
            for _ in range(5):
                self.writer(frame, fmt="rgb")

    def close(self):
        pass


class NullActions:
    actions = {}

    def play(self, name, text=None):
        return False


def _read_sync_config() -> int:
    sync = config_mod.miniyaml.load_file(str(Path(__file__).with_name("config.yaml"))).get("sync", {})
    return int(os.environ.get("LIVEBIZ_SYNC_AUDIO_COMPENSATION_MS",
                             sync.get("audio_compensation_ms", 0)))


def _create_rtmp_sink(target: str, fps: int, resolution: tuple[int, int], audio_delay_ms: int) -> RTMPSink:
    return RTMPSink(target, fps=fps, resolution=resolution, audio_delay_ms=audio_delay_ms)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LiveBiz RTMP runner")
    p.add_argument("--fake", action="store_true", help="run offline Scheduler + Ditto + fake TTS to local FLV")
    p.add_argument("--real-local", action="store_true", help="run real Ditto/TTS locally without RTMP")
    p.add_argument("--demo", action="store_true", help="use configured product script and its qa.json")
    p.add_argument("--danmaku", choices=("simulator", "douyin"))
    p.add_argument("--room", help="Douyin web_rid")
    p.add_argument("--duration", type=float, default=90)
    p.add_argument("--source", help="Ditto reference source")
    p.add_argument("--platform", default="bilibili", choices=("douyin", "kuaishou", "channels", "bilibili", "youtube"))
    p.add_argument("--rtmp-server")
    p.add_argument("--rtmp-key")
    p.add_argument("--out", default="live_out.flv")
    p.add_argument("--hls", help="real-local 模式下把画面+音频输出为 HLS 到该目录，与 --out 二选一，--hls 优先")
    p.add_argument("--script", help="text file, one utterance per line")
    p.add_argument("--go", action="store_true", help="explicitly permit real RTMP process startup")
    p.add_argument("--stream", action="store_true", help="use Ditto continuous stream session")
    return p.parse_args()


def _demo_paths(cfg: dict, script_override: str | None, demo: bool) -> tuple[str | None, str]:
    script = script_override
    if demo and not script:
        configured_script = cfg.get("script", {}).get("path")
        if configured_script:
            script = config_mod.resolve(cfg, configured_script)
    if cfg["brain"]["qa_path"]:
        qa_path = config_mod.resolve(cfg, cfg["brain"]["qa_path"])
    else:
        qa_script = script or cfg.get("script", {}).get("path")
        if qa_script:
            qa_script = config_mod.resolve(cfg, qa_script)
            qa_path = str(Path(qa_script).expanduser().resolve().parent / "qa.json")
        else:
            qa_path = ""
    return script, qa_path


def _run_real_local(path: Path, script_path: str | None, danmaku: str = "simulator",
                    room: str | None = None, duration_s: float = 90,
                    sdk_factory=None, tts_factory=None, source_factory=None,
                    demo: bool = False, hls_dir: str | None = None) -> dict:
    if duration_s <= 0:
        raise ValueError("--duration must be greater than zero")
    if danmaku == "douyin" and not room:
        raise ValueError("--room is required when --danmaku douyin")
    if not _source_override:
        raise ValueError("真本地模式必须提供 Ditto 参考图 --source")

    cfg = config_mod.load("config.yaml")
    configured_script = script_path
    script_path, qa_path = _demo_paths(cfg, script_path, demo)
    if configured_script is None and not demo:
        script_path = None
    cfg["sync"] = {"audio_compensation_ms": _read_sync_config()}
    cfg["engine"]["type"] = "ditto"
    cfg["engine"]["ditto_stream_mode"] = True
    cfg["engine"]["ditto_pacing_enabled"] = True
    cfg["engine"]["ditto_reference_image_path"] = _source_override
    cfg["engine"]["ditto_output_path"] = str(path)
    cfg["script"]["start_delay"] = 0
    cfg["scheduler"]["tick"] = min(float(cfg["scheduler"].get("tick", 0.05)), 0.05)
    if danmaku == "douyin":
        cfg.setdefault("danmaku", {})["room_id"] = str(room)

    from long_test import build_tts
    tts = (tts_factory or build_tts)(cfg, False)
    if hls_dir:
        actual_sink = HLSSink(cfg, hls_dir,
                              audio_delay_ms=int((cfg.get("hls") or {}).get("audio_delay_ms", 0)))
    else:
        actual_sink = FileSink(str(path), ffmpeg_path=(cfg.get("rtmp") or {}).get("ffmpeg_path") or "ffmpeg")
    gesture_cfg = cfg.get("gesture") or {}
    mux = GestureMux(actual_sink, gesture_cfg) if gesture_cfg.get("enabled", False) else None
    engine_sink = mux or actual_sink
    audio_sink = _AudioByteSink(actual_sink if hls_dir else None)
    pose_cfg = cfg.get("pose_rotate") or {}
    engine_cls = (PoseRotateEngine if pose_cfg.get("enabled") and len(pose_cfg.get("refs", [])) >= 2
                  else DittoEngine)
    engine = engine_cls(cfg, sdk_factory=sdk_factory, sink=engine_sink,
                        tts=lambda text: tts.synthesize(text).pcm)
    if script_path:
        script_data = load_script(script_path)
    else:
        script_data = {"product": "live", "segments": [{"id": "s1", "lines": ["欢迎来到直播间。"]}]}
    script = ScriptLoop(script_data, max_rounds=0)
    source = _make_real_source(cfg, danmaku, source_factory)
    brain = Brain(cfg, qa_path)
    sched = Scheduler(cfg, engine, brain, script, NullActions(), source)
    events_received: dict[str, int] = {}
    original_poll = source.poll
    def poll_counted():
        events = original_poll()
        for event in events:
            events_received[event.type] = events_received.get(event.type, 0) + 1
        return events
    source.poll = poll_counted

    utterances = 0
    interrupts = 0
    original_interrupt = engine.interrupt
    def interrupt():
        nonlocal interrupts
        interrupts += 1
        return original_interrupt()
    engine.interrupt = interrupt
    def say(text: str, interrupt: bool = False, type_: str = "echo") -> bool:
        nonlocal utterances
        pcm = tts.synthesize(text).pcm
        cover_started = False
        if isinstance(engine, PoseRotateEngine) and (utterances + 1) % engine.every_n_utterances == 0:
            cover_started = bool(mux is not None and mux.trigger(
                from_ref=engine._refs[engine._active], to_ref=engine._refs[(engine._active + 1) % len(engine._refs)],
                from_pose="a" if engine._active == 0 else "b", to_pose="b" if engine._active == 0 else "a"))
            engine.switch()
        if cover_started:
            _wait_for_gesture_audio(mux)
        ok = engine.enqueue(pcm)
        if ok:
            audio_sink.write_audio(pcm)
            utterances += 1
            if isinstance(engine, PoseRotateEngine):
                engine.utterances = utterances
        return ok
    engine.say = say

    started = time.monotonic()
    last_utterance = started
    last_gesture = -1e9
    gesture_idle_after = float(gesture_cfg.get("idle_after_s", 20))
    gesture_min_interval = float(gesture_cfg.get("min_interval_s", 240))
    hls_report = None
    try:
        if not engine.start_stream():
            raise RuntimeError("Ditto stream warmup failed")
        source.start()
        # Warmup is setup time, not part of the requested live window.
        started = time.monotonic()
        deadline = started + duration_s
        sched.started_at = started
        sched.gap_until = started
        while time.monotonic() < deadline:
            now = time.monotonic()
            sched.tick(now)
            if mux:
                if sched.current is not None:
                    last_utterance = now
                    if not mux.is_playing():
                        mux.cut()
                elif not sched.pending and now - last_utterance >= gesture_idle_after and now - last_gesture >= gesture_min_interval:
                    current_ref = (engine._refs[engine._active] if isinstance(engine, PoseRotateEngine) else None)
                    if mux.trigger(from_ref=current_ref, to_ref=current_ref):
                        last_gesture = now
            time.sleep(min(0.01, max(0, deadline - time.monotonic())))
    finally:
        if hls_dir:
            hls_report = {"dir": hls_dir, "playlist": "live.m3u8",
                          "audio_delay_ms": int((cfg.get("hls") or {}).get("audio_delay_ms", 0)),
                          "dropped_frames": actual_sink.dropped_frames,
                          "dropped_audio_chunks": actual_sink.dropped_audio_chunks}
        try:
            engine.stop_stream()
        finally:
            try:
                source.close()
            finally:
                engine.close()
    report = {"mode": "real-local", "danmaku": danmaku, "room": room,
            "duration_s": duration_s, "frames": getattr(actual_sink, "count", getattr(actual_sink, "frame_count", 0)),
            "audio_bytes": audio_sink.audio_bytes, "events_received_by_type": events_received,
            "utterances_spoken": utterances, "interrupts": interrupts,
            "qa_rule_hits": sched.qa_rule_hits}
    report["gesture"] = mux.stats() if mux else {"enabled": False, "plays": 0, "dropped_engine_frames": 0, "cuts": 0}
    if hls_report is not None:
        report["hls"] = hls_report
    return report


class _AudioByteSink:
    def __init__(self, forward_sink=None):
        self.audio_bytes = 0
        self.forward_sink = forward_sink
    def write_audio(self, pcm):
        self.audio_bytes += len(pcm)
        if self.forward_sink is not None:
            self.forward_sink.write_audio(pcm)


_source_override = None


def _make_real_source(cfg, danmaku, source_factory=None):
    if source_factory:
        return source_factory(cfg)
    if danmaku == "douyin":
        from livebiz.danmaku_douyin import DouyinSource
        return DouyinSource(cfg)
    return SimulatorSource(cfg)


def _run_fake(path: Path, preset: dict, script_path: str | None, stream: bool = False,
              demo: bool = False) -> dict:
    cfg = config_mod.load("config.yaml")
    script_path, qa_path = _demo_paths(cfg, script_path, demo)
    cfg["sync"] = {"audio_compensation_ms": _read_sync_config()}
    cfg["engine"]["type"] = "ditto"
    cfg["engine"]["ditto_pacing_enabled"] = False
    cfg["engine"]["use_is_speaking"] = True
    cfg["engine"]["ditto_stream_mode"] = bool(stream)
    cfg["script"]["start_delay"] = 0
    cfg["script"]["segment_gap"] = 0
    cfg["script"]["round_gap"] = 999
    cfg["scheduler"]["tick"] = 0.01
    cfg["scheduler"]["idle_after"] = 999

    width, height = min(preset["max_resolution"][0], 640), min(preset["max_resolution"][1], 360)
    sink = _create_rtmp_sink(str(path), preset["fps"], (64, 64), cfg["sync"]["audio_compensation_ms"])
    # This is the same utterance's exact PCM given to Ditto. The engine currently
    # has no PCM-output hook, so fake/live runner mirrors the TTS result on this
    # side path; calibrate audio_delay_ms against measured SDK timing on hardware.
    pcm_by_text: dict[str, bytes] = {}
    sample_pcm = b"\x00\x00" * 16000
    tts = TTSPipeline(cfg, synthesize_mp3=lambda text, _cfg: text.encode(),
                      decode_mp3=lambda data: sample_pcm)

    def synthesize(text: str) -> bytes:
        utterance = tts.synthesize(text)
        pcm_by_text[text] = utterance.pcm
        return utterance.pcm

    if script_path:
        script_data = load_script(script_path)
    else:
        script_data = {"product": "fake", "segments": [
            {"id": "s1", "lines": ["离线验收口播，音视频来自真实调度与引擎调用链。"]}
        ]}
    script = ScriptLoop(script_data, max_rounds=1)
    source = SimulatorSource(cfg)
    if demo:
        source.inject(DanmakuEvent("chat", user="demo", text="多少钱"))
    brain = Brain(cfg, qa_path)
    pose_cfg = cfg.get("pose_rotate") or {}
    engine_cls = (PoseRotateEngine if pose_cfg.get("enabled") and len(pose_cfg.get("refs", [])) >= 2
                  else DittoEngine)
    engine = engine_cls(cfg, sdk_factory=FakeStreamSDK, sink=sink, tts=synthesize)
    sched = Scheduler(cfg, engine, brain, script, NullActions(), source)
    # Scheduler invokes Engine.say; mirror each exact TTS utterance once after dispatch.
    original_say = engine.say

    def say(text: str, interrupt: bool = False, type_: str = "echo") -> bool:
        ok = original_say(text, interrupt=interrupt, type_=type_)
        if ok and text in pcm_by_text:
            sink.write_audio(pcm_by_text[text])
        return ok

    engine.say = say
    started = time.monotonic()
    try:
        if not engine.warmup():
            raise RuntimeError("fake Ditto warmup failed")
        source.start()
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            sched.tick(time.monotonic())
            if script.played >= len(script_data["segments"]) and not sched.current and not sched.pending and (stream or not engine.is_speaking()):
                if stream:
                    engine.stop_stream()
                break
            time.sleep(0.005)
        else:
            raise TimeoutError("fake Scheduler/Ditto run timed out")
    finally:
        source.close()
        engine.close()
    return {"frames": sink.frame_count, "dropped_frames": sink.dropped_frames,
            "audio_bytes": sink.audio_bytes_written, "elapsed_s": time.monotonic() - started,
            "resolution": [64, 64], "fps": preset["fps"], "requested_preset_resolution": [width, height],
            "qa_rule_hits": sched.qa_rule_hits}


def main() -> int:
    args = parse_args()
    # Configure the livebiz stderr sink before any real-local/stream work starts.
    setup_log("INFO")
    if args.danmaku is None:
        args.danmaku = "simulator"
    global _source_override
    _source_override = str(Path(args.source).expanduser()) if args.source else None
    if args.fake and args.real_local:
        raise SystemExit("--fake and --real-local are mutually exclusive")
    preset = get_preset(args.platform)
    target = None
    if args.rtmp_server or args.rtmp_key:
        if not (args.rtmp_server and args.rtmp_key):
            raise SystemExit("--rtmp-server and --rtmp-key must be supplied together")
        target = build_rtmp_url(args.rtmp_server, args.rtmp_key)
    if args.fake:
        out = Path(args.out).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        report = _run_fake(out, preset, args.script, args.stream, args.demo)
        print(json.dumps({"fake": True, "output": str(out), "platform": args.platform, **report}, indent=2))
        return 0
    if args.real_local:
        report = _run_real_local(Path(args.out).expanduser().resolve(), args.script,
                                 args.danmaku, args.room, args.duration, demo=args.demo, hls_dir=args.hls)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    if not args.go:
        raise SystemExit("real streaming is disabled by default; pass --go explicitly")
    if not target:
        raise SystemExit("real streaming requires --rtmp-server and --rtmp-key")
    from livebiz.config import load
    from livebiz.ditto_engine import FileSink
    del FileSink
    # Real inference SDK integration remains installation-specific; this runner
    # at least opens the configured RTMP output only after explicit --go.
    cfg = config_mod.load("config.yaml")
    audio_delay_ms = _read_sync_config()
    sink = _create_rtmp_sink(target, preset["fps"], preset["max_resolution"], audio_delay_ms)
    print(f"RTMPSink opened for {preset['display_name']} ({target}); source={args.source or 'config'}")
    sink.close()
    return 0


def _switch_pose_with_cover(engine, mux=None):
    """Start a gesture cover before the existing pose switch sequence."""
    if mux is not None:
        refs = getattr(engine, "_refs", [])
        active = getattr(engine, "_active", 0)
        if len(refs) >= 2:
            mux.trigger(from_ref=refs[active], to_ref=refs[(active + 1) % len(refs)],
                        from_pose="a" if active == 0 else "b", to_pose="b" if active == 0 else "a")
        else:
            mux.trigger()
    return engine.switch()


def _wait_for_gesture_audio(mux, poll_s: float = 0.01) -> bool:
    """Wait for a cover clip and its fade-out before allowing speech audio."""
    timeout_s = max(0.0, float(mux.audio_wait_timeout_s()))
    started = time.monotonic()
    deadline = started + timeout_s
    while mux.is_playing():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            waited_ms = round((time.monotonic() - started) * 1000)
            log.warning("gesture audio wait timeout waited_ms=%d limit_ms=%d", waited_ms,
                        round(timeout_s * 1000))
            timeout = getattr(mux, "timeout", None)
            if timeout is not None:
                timeout()
            return False
        time.sleep(min(poll_s, remaining))
    waited_ms = round((time.monotonic() - started) * 1000)
    log.info("gesture audio wait complete waited_ms=%d", waited_ms)
    return True


if __name__ == "__main__":
    raise SystemExit(main())


