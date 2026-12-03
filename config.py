"""配置加载：内置默认值 ← config.yaml ← 环境变量 LIVEBIZ_<段>_<键>（后者优先）。

所有键都必须在 DEFAULTS 里有默认值；文件里出现未知键只告警（多半是拼写错误），
类型不对直接报错，避免带着错配置开播。
"""
from __future__ import annotations

import copy
import logging
import os

from . import miniyaml

log = logging.getLogger("livebiz.config")


class ConfigError(ValueError):
    pass


DEFAULTS = {
    "engine": {
        "type": "livetalking",
        "base_url": "http://127.0.0.1:8010",
        "sessionid": "",                  # 空 = 启动时从 /api/admin/sessions 自动发现
        "timeout": 5.0,                   # 单次请求超时（秒）
        "retries": 1,                     # 失败重试次数
        "interrupt_path": "/interrupt_talk",
        "use_is_speaking": True,          # 用 /is_speaking 判断播完；关掉则纯按字数估时
        "status_timeout": 1.5,            # /is_speaking 轮询的超时（短，不重试）
        "ditto_cfg_pkl_path": "checkpoints/ditto_cfg/v0.4_hubert_cfg_trt_online.pkl",
        "ditto_data_root": "data",
        "ditto_repo_path": "",
        "ditto_reference_image_path": "data/ditto/source.png",
        "ditto_output_path": "data/ditto/output.mp4",
        "ditto_interrupt_mode": "fast_flush",
        "ditto_pacing_enabled": True,
    },
    "ditto": {
        "utterance_fade_out_ms": 0,
        "sampling_timesteps": None,
    },
    "script": {
        "path": "data/demo_product/script.json",
        "segment_gap": 0.8,               # 段间静默（秒），由调度器计时控制
        "round_gap": 8.0,                 # 一轮播完到下一轮的休息（秒）；<= segment_gap 即不休息
        "max_rounds": 0,                  # 0 = 无限循环
        "start_delay": 1.0,               # 启动后多久开始第一段
    },
    "brain": {
        "qa_path": "",                    # 空 = 话术脚本同目录的 qa.json
        "max_answer_chars": 60,
        "fallback_cooldown": 15.0,        # 兜底话术最短间隔（秒），防止刷屏时反复念
    },
    "llm": {
        "base_url_env": "OPENAI_BASE_URL",  # 这里填的是“环境变量名”，不是值
        "api_key_env": "OPENAI_API_KEY",
        "model_env": "OPENAI_MODEL",
        "timeout": 8.0,
    },
    "scheduler": {
        "qa_mode": "after_segment",       # after_segment = 当前段播完插入；interrupt = 立即打断
        "replay_interrupted": True,       # 被打断的话术段，答完后是否从头重播
        "idle_after": 6.0,
        "welcome_cooldown": 60.0,
        "gift_cooldown": 5.0,             # 同一用户连送礼物，这段时间内只谢一次
        "like_thanks_every": 50,          # 累计多少个赞口播感谢一次；0 = 不谢
        "qa_max_pending": 5,
        "social_max_pending": 3,          # 欢迎 / 感谢各自的排队上限
        "welcome_text": "欢迎{user}来到直播间！",
        "gift_text": "感谢{user}送的{gift}！",
        "like_text": "感谢大家的点赞！",
        "tick": 0.05,
    },
    "playback": {
        "chars_per_sec": 4.5,             # 口播语速估计（字/秒）
        "tts_latency": 1.0,               # 估时里给 TTS 起播留的余量（秒）
        "poll_interval": 0.3,
        "end_stable": 0.5,                # 连续静音多久算播完（跨过句间停顿）
        "min_frac": 0.5,                  # 至少过了估算时长的这个比例才允许判定播完
        "fail_backoff": 3.0,              # 引擎调用失败后等多久再排下一条
    },
    "tts": {
        "voice": "zh-CN-XiaoxiaoNeural",
        "rate": "+0%",
        "volume": "+0%",
        "ffmpeg_path": "ffmpeg",
        "cache_dir": "data/tts_cache",
        "max_chars": 120,
        "sentence_gap_s": 0.8,
    },
    "rtmp": {
        "encoder": "auto",
        "preset": "veryfast",
        "ffmpeg_path": "ffmpeg",
    },
    "hls": {
        "ffmpeg_path": "",
        "preset": "veryfast",
        "fps": 25,
        "width": 1080,
        "height": 1920,
        "audio_sample_rate": 16000,
        "audio_delay_ms": 0,
    },
    "gesture": {
        "enabled": False,
        "clips": ["data/gestures/g1.mp4", "data/gestures/g2.mp4", "data/gestures/g3.mp4", "data/gestures/g4_hum.mp4"],
        "crossfade_frames": 12,
        "fps": 25.0,
        "max_duration_s": 10.0,
        "audio_wait_grace_s": 2.0,
    },
    "pose_rotate": {
        "enabled": False,
        "refs": [],
        "every_n_utterances": 30,
    },
    "actions": {"path": "actions.json"},
    "danmaku": {"source": "simulator", "file": "", "speed": 1.0},
    "logging": {"level": "INFO", "file": ""},
}

QA_MODES = ("after_segment", "interrupt")


def _coerce(default, value, where: str):
    """把配置值转成与默认值相同的类型。"""
    if default is None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)) or int(value) != value:
            raise ConfigError(f"{where} 应为正整数或 null，实际是 {value!r}")
        return int(value)
    if isinstance(default, bool):
        if isinstance(value, bool):
            return value
        raise ConfigError(f"{where} 应为 true/false，实际是 {value!r}")
    if isinstance(default, int):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or int(value) != value:
            raise ConfigError(f"{where} 应为整数，实际是 {value!r}")
        return int(value)
    if isinstance(default, float):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"{where} 应为数字，实际是 {value!r}")
        return float(value)
    if isinstance(default, list):
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            raise ConfigError(f"{where} 应为字符串列表，实际是 {value!r}")
        return list(value)
    return "" if value is None else str(value)


def _validate(cfg: dict) -> None:
    if cfg["scheduler"]["qa_mode"] not in QA_MODES:
        raise ConfigError(f"scheduler.qa_mode 只能是 {QA_MODES}")
    for sec, key in (("script", "segment_gap"), ("scheduler", "idle_after"), ("engine", "timeout")):
        if cfg[sec][key] < 0:
            raise ConfigError(f"{sec}.{key} 不能为负")
    if cfg["playback"]["chars_per_sec"] <= 0:
        raise ConfigError("playback.chars_per_sec 必须大于 0")
    if cfg["tts"]["max_chars"] <= 0:
        raise ConfigError("tts.max_chars 必须大于 0")
    if cfg["tts"]["sentence_gap_s"] < 0:
        raise ConfigError("tts.sentence_gap_s 不能为负")
    if cfg["hls"]["audio_delay_ms"] < 0:
        raise ConfigError("hls.audio_delay_ms 不能为负")
    for key in ("fps", "width", "height", "audio_sample_rate"):
        if cfg["hls"][key] <= 0:
            raise ConfigError(f"hls.{key} 必须大于 0")
    if cfg["gesture"]["crossfade_frames"] < 0:
        raise ConfigError("gesture.crossfade_frames 不能为负")
    for key in ("fps", "max_duration_s", "audio_wait_grace_s"):
        if cfg["gesture"][key] <= 0:
            raise ConfigError(f"gesture.{key} 必须大于 0")
    if cfg["ditto"]["utterance_fade_out_ms"] < 0:
        raise ConfigError("ditto.utterance_fade_out_ms 不能为负")
    steps = cfg["ditto"]["sampling_timesteps"]
    if steps is not None and (isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0):
        raise ConfigError("ditto.sampling_timesteps 必须为正整数或 null")


def load(path: str = "", env=None) -> dict:
    """加载配置。path 为空则只用默认值 + 环境变量。相对路径以配置文件所在目录为基准。"""
    env = os.environ if env is None else env
    cfg = copy.deepcopy(DEFAULTS)
    base_dir = os.getcwd()
    if path:
        base_dir = os.path.dirname(os.path.abspath(path))
        data = miniyaml.load_file(path)
        if not isinstance(data, dict):
            raise ConfigError(f"{path} 顶层必须是映射")
        for sec, body in data.items():
            if sec not in DEFAULTS:
                log.warning("配置里有未知段 %r，已忽略", sec)
                continue
            if body is None:
                continue
            if not isinstance(body, dict):
                raise ConfigError(f"配置段 {sec} 必须是映射")
            for key, value in body.items():
                if key not in DEFAULTS[sec]:
                    log.warning("配置里有未知键 %s.%s，已忽略", sec, key)
                    continue
                cfg[sec][key] = _coerce(DEFAULTS[sec][key], value, f"{sec}.{key}")
    for sec, body in DEFAULTS.items():
        for key, default in body.items():
            name = f"LIVEBIZ_{sec}_{key}".upper()
            if name in env:
                raw = env[name]
                value = raw if isinstance(default, str) else miniyaml.parse_scalar(raw)
                cfg[sec][key] = _coerce(default, value, name)
    _validate(cfg)
    cfg["_base_dir"] = base_dir
    return cfg


def resolve(cfg: dict, path: str) -> str:
    """把配置里的相对路径解析成绝对路径。"""
    if not path or os.path.isabs(path):
        return path
    return os.path.join(cfg.get("_base_dir") or os.getcwd(), path)
