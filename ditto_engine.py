"""Ditto（StreamSDK）引擎适配：与 EngineClient 同一套接口，给调度器无感切换。

架构（说话流程）：
  Scheduler.say(text)
    → tts(text) 产出音频（整句文件 / PCM / ndarray）
    → to_pcm16k 归一成 16 kHz 单声道 float32
    → 入 FIFO 队列（非阻塞返回，调度循环不被堵住）
    → 后台单线程按 iter_chunks 切块（步进 3200 采样 = 5 帧 @25fps = 0.2 s，
      窗长 6480），逐块调 sdk.run_chunk(chunk, chunksize=(3,5,2))
    → SDK 通过 sdk.writer(img, fmt="rgb") 回调吐帧 → 帧适配器 → FrameSink

打断流程（只在块边界生效，绝不切半块）：
  interrupt() 非阻塞置标志并清空队列 → 喂块线程在下一块之前停下 →
  fast_flush：再喂 flush_chunks 个全零静音块把滑窗推出来，等管线吐完。
    代价：多 flush_chunks*0.2 s 闭嘴帧，无重建成本（默认，推荐）。
  restart：停喂后 sdk.close() 再重新 setup。
    代价：每次打断约 3.4 s 重建，期间冻帧/黑窗，后续话语排队等待。
  吐完时记录 last_interrupt_latency = 最后一帧时刻 - 打断信号时刻，供上层评估。

帧出口：
  FrameSink.write_frame(frame, fmt="rgb")。内置 NullSink（计数丢弃）与
  FileSink（调试用，攒成 MP4）。WebRTC / RTMP 只留接口注释，见文件末尾 TODO。

性能余量：实测流式 RTF 0.67（稳态 41.6 fps，首帧 0.40 s），按 0.2 s/块的实时
节奏喂，每块有约 0.066 s 余量，不会积压；pacing 关掉则连续灌（仅调试用）。

动作线：Ditto 没有 audiotype 概念，set_audiotype 是 no-op + 日志。
动作改走「源视频段切换」（换 reference 源），不在本任务范围。

SDK 方法只用实测钉死的四个：setup / run_chunk / close / writer 属性，
全部 getattr + try 防御；ditto 仓库不在本机时模块照常可导入。
"""
from __future__ import annotations

import atexit
import logging
import os
import queue
from collections import deque
import subprocess
import threading
import time
from abc import ABC, abstractmethod

import numpy as np

log = logging.getLogger("livebiz.ditto")

# —— 钉死的流式参数（实测：8.064 s = 129024 采样 = 41 块）——————————————
SAMPLE_RATE = 16000
CHUNK_STEP = 3200          # 每块步进 = 5 帧 @25fps
CHUNK_WINDOW = 6480        # 窗长（run_chunk 输入恒定长度）
CHUNKSIZE = (3, 5, 2)      # 实测钉死，不要改
FPS = 25
FRAMES_PER_CHUNK = 5
CHUNK_PERIOD = 0.2         # 实时节奏：一块 0.2 秒（RTF 0.67，余量约 0.066 s）
# 公开 inference.py 在线模式在音频前补 chunksize[0]*640=1920 个 0 作回看上下文。
# 待上机复核：8.064 s 音频补与不补都是 41 块，不影响块数。
PRE_PAD = 1920
SETUP_COST_S = 3.4         # setup 实测耗时，restart 打断的代价按它估算
TAIL_FLUSH_FRAMES = 8      # close() 时滑窗尾部多冲出的帧数（约数）

_SENTINEL = object()


# —— 音频归一 —————————————————————————————————————————————
def to_pcm16k(audio, sr=None) -> np.ndarray:
    """把各种形态的音频归一成 16 kHz 单声道 float32。

    接受：文件路径（str / PathLike）、s16le 16k 单声道 bytes、ndarray
    （int16 按 /32768 归一，二维 (n, ch) 取通道均值）、以及 (ndarray, sr) 元组。
    """
    if isinstance(audio, tuple):
        audio, sr = audio
    if isinstance(audio, (str, os.PathLike)):
        return _load_audio_file(os.fspath(audio))
    if isinstance(audio, (bytes, bytearray)):
        pcm = np.frombuffer(bytes(audio), dtype="<i2").astype(np.float32) / 32768.0
        return np.ascontiguousarray(pcm)
    pcm = np.asarray(audio)
    if pcm.ndim == 2:
        pcm = pcm.mean(axis=1)
    pcm = np.ascontiguousarray(pcm, dtype=np.float32)
    if np.issubdtype(np.asarray(audio).dtype, np.integer):
        pcm = pcm / 32768.0
    if sr and int(sr) != SAMPLE_RATE:
        pcm = _resample(pcm, int(sr), SAMPLE_RATE)
    return np.ascontiguousarray(pcm, dtype=np.float32)


def apply_utterance_fade_out(pcm: np.ndarray, fade_out_ms=0) -> np.ndarray:
    """Return an engine-only PCM copy with a linear tail fade."""
    pcm = np.ascontiguousarray(pcm, dtype=np.float32).reshape(-1)
    samples = min(len(pcm), max(0, round(float(fade_out_ms) * SAMPLE_RATE / 1000)))
    if samples <= 0:
        return pcm.copy()
    result = pcm.copy()
    result[-samples:] *= np.linspace(1.0, 0.0, samples, dtype=np.float32)
    return result


def _load_audio_file(path: str) -> np.ndarray:
    """读音频文件：soundfile → librosa → ffmpeg 子进程，谁在用谁。"""
    try:
        import soundfile as sf
        data, sr = sf.read(path, dtype="float32", always_2d=False)
        return to_pcm16k(data, sr)
    except Exception as e:  # noqa: BLE001  缺库或读失败都退到下一条路
        log.debug("soundfile 读取失败（%s），尝试下一条路", e)
    try:
        import librosa
        data, sr = librosa.load(path, sr=SAMPLE_RATE, mono=True)
        return np.ascontiguousarray(data, dtype=np.float32)
    except Exception as e:  # noqa: BLE001
        log.debug("librosa 读取失败（%s），退回 ffmpeg", e)
    return _ffmpeg_decode(path)


def _ffmpeg_decode(path: str) -> np.ndarray:
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-f", "f32le", "-ac", "1",
           "-ar", str(SAMPLE_RATE), "-"]
    out = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype="<f4").copy()


def _resample(pcm: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    try:
        import librosa
        return np.ascontiguousarray(librosa.resample(pcm, orig_sr=src_sr, target_sr=dst_sr),
                                    dtype=np.float32)
    except Exception:  # noqa: BLE001  没有 librosa 就线性插值，够喂嘴型
        n = max(1, int(round(len(pcm) * dst_sr / src_sr)))
        x = np.linspace(0.0, 1.0, len(pcm), endpoint=False)
        return np.interp(np.linspace(0.0, 1.0, n, endpoint=False), x, pcm).astype(np.float32)


# —— 分块 —————————————————————————————————————————————————
def iter_chunks(audio: np.ndarray, step: int = CHUNK_STEP, window: int = CHUNK_WINDOW,
                pre_pad: int = 0):
    """按步进切窗。第 i 块 = audio[i*step : i*step+window]，不足补零到 window。

    块数 = ceil(len/step)；空音频 0 块。输出恒为 float32、长度 window。
    """
    audio = np.ascontiguousarray(audio, dtype=np.float32).reshape(-1)
    if pre_pad:
        audio = np.concatenate([np.zeros(pre_pad, dtype=np.float32), audio])
    n = len(audio)
    if n == 0:
        return
    count = (n + step - 1) // step
    for i in range(count):
        start = i * step
        chunk = np.zeros(window, dtype=np.float32)
        end = min(start + window, n)
        chunk[:end - start] = audio[start:end]
        yield chunk


# —— 帧出口 ———————————————————————————————————————————————
class FrameSink(ABC):
    """帧出口基类。SDK 回调的 1080×1920 RGB 帧最终都落到这里。"""

    @abstractmethod
    def write_frame(self, frame, fmt: str = "rgb") -> None:
        ...

    def close(self) -> None:
        pass


class NullSink(FrameSink):
    """计数后丢弃。默认出口，也是测试里核对帧数的探针。"""

    def __init__(self):
        self.count = 0
        self._lock = threading.Lock()

    def write_frame(self, frame, fmt: str = "rgb") -> None:
        with self._lock:
            self.count += 1


class FileSink(FrameSink):
    """把 RGB 帧写入文件；输入像素格式由本类明确声明为 rgb24。"""

    def __init__(self, path: str, fps: int = FPS, ffmpeg_path: str = "ffmpeg"):
        self.path = path
        self.fps = fps
        self.ffmpeg_path = ffmpeg_path
        self.count = 0
        self._lock = threading.Lock()
        self._writer = None
        self._proc = None
        self._size = None

    def write_frame(self, frame, fmt: str = "rgb") -> None:
        img = np.asarray(frame)
        if img.ndim != 3 or img.shape[2] != 3:
            raise ValueError(f"expected HxWx3 frame, got {img.shape}")
        if fmt.lower() == "bgr":
            img = img[..., ::-1]
        elif fmt.lower() != "rgb":
            raise ValueError(f"unsupported frame format: {fmt!r}")
        img = np.ascontiguousarray(img, dtype=np.uint8)
        with self._lock:
            if self._writer is None and self._proc is None:
                self._open(img)
            if self._proc is not None and self._proc.stdin:
                self._proc.stdin.write(img.tobytes())
            self.count += 1

    def _open(self, img: np.ndarray) -> None:
        h, w = img.shape[:2]
        self._size = (w, h)
        # Do not delegate raw-frame interpretation to imageio. Its plugin/backend
        # selection varies by extension and version; an incorrect input pix_fmt
        # turns otherwise valid RGB data into the observed magenta video.
        cmd = [self.ffmpeg_path, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{w}x{h}", "-r", str(self.fps), "-i", "-",
               "-c:v", "flv", "-pix_fmt", "yuv420p", self.path]
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def close(self) -> None:
        with self._lock:
            if self._writer is not None:
                self._writer.close()
                self._writer = None
            if self._proc is not None:
                if self._proc.stdin:
                    self._proc.stdin.close()
                self._proc.wait(timeout=30)
                self._proc = None


# TODO(WebRTCSink): 选型未定，aiortc（进程内直接推 WebRTC）vs 先推 RTMP 再由
#   外部服务转封装，见 DITTO_INTEGRATION.md 未决问题。接口形态：
#   class WebRTCSink(FrameSink): write_frame 把 RGB 帧送进 VideoStreamTrack。
# TODO(RTMPSink): ffmpeg 子进程 `-f flv rtmp://...`，与 FileSink 同一条管道，
#   只是输出地址不同；等推流地址方案定了再实现。


# —— SDK 帧适配器 ——————————————————————————————————————————
class _FrameAdapter:
    """替换 sdk.writer：线程安全计数、记最后一帧时刻、转发给 sink。"""

    def __init__(self, sink: FrameSink):
        self.sink = sink
        self.frames = 0
        self.last_frame_at = None
        self._lock = threading.Lock()
        self._budgets = deque()
        self.stream_mode = False

    def begin_sentence(self, frame_limit: int) -> None:
        with self._lock:
            self._budgets.append({"limit": max(0, int(frame_limit)), "written": 0})

    def end_sentence(self) -> None:
        # Retain unfinished budgets: callbacks arriving between utterances still
        # belong to the oldest sentence that has not reached its frame limit.
        pass

    def cancel_sentence(self) -> None:
        """Discard the active sentence budget so interrupt-tail frames cannot migrate."""
        with self._lock:
            if self._budgets:
                self._budgets.popleft()

    def __call__(self, img, fmt: str = "rgb") -> None:
        now = time.perf_counter()
        with self._lock:
            if self.stream_mode:
                self.frames += 1
                self.last_frame_at = now
                accept = True
            else:
                accept = False
            while self._budgets and self._budgets[0]["written"] >= self._budgets[0]["limit"]:
                self._budgets.popleft()
            if not self.stream_mode and not self._budgets:
                return
            if not self.stream_mode:
                budget = self._budgets[0]
                budget["written"] += 1
                self.frames += 1
                self.last_frame_at = now
        try:
            self.sink.write_frame(img, fmt)
        except Exception as e:  # noqa: BLE001  出口出错不能拖垮管线线程
            log.error("[决策] 帧出口写入失败（第 %d 帧）：%s", self.frames, e)

    def close(self) -> None:
        pass  # SDK close 时会调 writer.close()；sink 的寿命由引擎管，这里不动

    def snapshot(self):
        with self._lock:
            return self.frames, self.last_frame_at


# —— 引擎 —————————————————————————————————————————————————
class DittoEngine:
    """StreamSDK 的调度器侧封装。方法签名与 EngineClient 完全一致。"""

    def __init__(self, cfg: dict, sdk_factory=None, sink: FrameSink = None, tts=None,
                 flush_chunks: int = 2, drain_timeout: float = 0.5):
        eng = cfg["engine"]
        self.cfg_pkl = os.path.expanduser(eng["ditto_cfg_pkl_path"])
        self.data_root = os.path.expanduser(eng["ditto_data_root"])
        self.repo_path = os.path.expanduser(eng["ditto_repo_path"])
        self.reference = os.path.expanduser(eng["ditto_reference_image_path"])
        self.output_path = os.path.expanduser(eng["ditto_output_path"])
        self.pacing = bool(eng["ditto_pacing_enabled"])
        self.stream_mode = bool(eng.get("ditto_stream_mode", eng.get("ditto_stream_enabled", False)))
        self.interrupt_mode = eng["ditto_interrupt_mode"]
        ditto_cfg = cfg.get("ditto", {})
        self.utterance_fade_out_ms = ditto_cfg.get("utterance_fade_out_ms", 0)
        self.sampling_timesteps = ditto_cfg.get("sampling_timesteps")
        self.sdk_factory = sdk_factory or self._default_factory
        self.sink = sink or NullSink()
        self.tts = tts
        self.flush_chunks = flush_chunks
        self.drain_timeout = drain_timeout

        self._sdk = None
        self._adapter = _FrameAdapter(self.sink)
        self._queue = queue.Queue()          # (utt_id, pcm) 或 _SENTINEL
        self._utt_seq = 0
        self._lock = threading.Lock()
        self._interrupt = threading.Event()
        self._t_interrupt = None
        self._interrupt_pending = False      # 有打断还没结算延迟
        self._busy = False                   # 正在喂块 / flush / 等管线吐完
        self._closed = False
        self._stream_active = False
        self._stream_q = queue.Queue()
        self._stream_thread = None
        self._stream_stop = threading.Event()
        self._stream_fed_samples = 0
        self._stream_inflight_samples = 0
        self._stream_pending_samples = 0
        self._stream_audio_active = False
        self._stream_next_chunk_at = None

        # 观测（测试与上层评估用）
        self.feed_log = []                   # (utt_id, chunk_idx, perf_counter)
        self.frames_out = 0
        self.chunks_fed = 0
        self.last_interrupt_latency = None
        self.interrupt_latencies = []

        self._worker = threading.Thread(target=self._loop, name="ditto-feed", daemon=True)
        self._worker.start()
        atexit.register(self.close)

    # —— 生命周期 ————————————————————————————————————————
    def _default_factory(self):
        if self.repo_path and self.repo_path not in sys_path():
            import sys
            sys.path.insert(0, self.repo_path)
        from stream_pipeline_online import StreamSDK  # ditto 仓库，本机可能没有
        return StreamSDK(self.cfg_pkl, self.data_root)

    def warmup(self) -> bool:
        """懒加载 setup（约 3.4 s），幂等。失败记日志返回 False，不抛异常。"""
        with self._lock:
            if self._sdk is not None:
                return True
        try:
            sdk = self.sdk_factory()
            # setup(source_path, output_path) 的参数形式取自公开仓库
            # stream_pipeline_online.py，用户只钉死了"setup() 建管线"，上机需复核。
            setup = getattr(sdk, "setup", None)
            if setup is None:
                raise AttributeError("StreamSDK 没有 setup 方法")
            setup_kwargs = {}
            if self.sampling_timesteps is not None:
                setup_kwargs["sampling_timesteps"] = self.sampling_timesteps
            setup(self.reference, self.output_path, **setup_kwargs)
            sdk.writer = self._adapter
        except Exception as e:  # noqa: BLE001
            log.error("[决策] Ditto 管线建立失败：%s（调度继续，后续口播都会失败）", e)
            return False
        with self._lock:
            if self._sdk is None:
                self._sdk = sdk
            else:  # 并发 warmup，后来者关掉自己建的那份
                _safe_close(sdk)
        log.info("[决策] Ditto 管线已建立（cfg=%s, sampling_timesteps=%s）", self.cfg_pkl,
                 self.sampling_timesteps if self.sampling_timesteps is not None else "default")
        return True

    def close(self) -> None:
        """幂等。停后台线程，关掉 SDK 与帧出口。"""
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self.stop_stream()
        self._queue.put(_SENTINEL)
        self._worker.join(timeout=10)
        self._close_sdk()
        try:
            self.sink.close()
        except Exception as e:  # noqa: BLE001
            log.warning("帧出口关闭失败：%s", e)

    # —— EngineClient 接口 ————————————————————————————————
    def discover_session(self) -> bool:
        """Ditto 没有会话概念：启动时直接预热，把 3.4 s 的 setup 放在开播前。"""
        return self.warmup()

    def say(self, text: str, interrupt: bool = False, type_: str = "echo") -> bool:
        """tts(text) → say_audio。type_ 只为与 EngineClient 签名对齐，Ditto 不用。"""
        if self.tts is None:
            log.error("[决策] 未配置 TTS，无法把台词转成音频：%s", text[:40])
            return False
        try:
            audio = self.tts(text)
        except Exception as e:  # noqa: BLE001
            log.error("[决策] TTS 失败：%s（台词：%s）", e, text[:40])
            return False
        return self.say_audio(audio, interrupt=interrupt)

    def say_audio(self, audio, sr=None, interrupt: bool = False) -> bool:
        """音频入队，非阻塞返回。interrupt=True 时先打断当前句再入队。"""
        if self._closed:
            log.error("[决策] 引擎已关闭，丢弃口播")
            return False
        try:
            pcm = to_pcm16k(audio, sr)
        except Exception as e:  # noqa: BLE001
            log.error("[决策] 音频转换失败：%s", e)
            return False
        if interrupt:
            self.interrupt()
        pcm = apply_utterance_fade_out(pcm, self.utterance_fade_out_ms)
        if self.stream_mode:
            return self.enqueue(pcm)
        with self._lock:
            self._utt_seq += 1
            utt_id = self._utt_seq
        self._queue.put((utt_id, pcm))
        return True

    def start_stream(self) -> bool:
        """Open one continuous SDK session; silence keeps the pipeline warm."""
        if self._closed or not self.warmup():
            return False
        with self._lock:
            if self._stream_active:
                return True
            self._stream_active = True
            self._stream_stop.clear()
            self._adapter.stream_mode = True
            self._stream_thread = threading.Thread(target=self._stream_loop, name="ditto-stream", daemon=True)
            self._stream_thread.start()
        return True

    def enqueue(self, pcm_bytes) -> bool:
        """Queue PCM for the continuous session (bytes, ndarray, or (audio, sr))."""
        if not self.start_stream():
            return False
        try:
            pcm = to_pcm16k(pcm_bytes)
        except Exception as e:
            log.error("[决策] 流音频转换失败：%s", e)
            return False
        with self._lock:
            self._stream_pending_samples += len(pcm)
        self._stream_q.put(pcm)
        return True

    def stop_stream(self) -> None:
        with self._lock:
            active = self._stream_active
            self._stream_active = False
            self._stream_stop.set()
        thread = self._stream_thread
        if active and thread:
            thread.join(timeout=5)
            if thread.is_alive():
                log.warning("流线程在 5 秒 join 超时后仍存活")
        self._stream_thread = None

    def _stream_loop(self) -> None:
        carry = np.empty(0, dtype=np.float32)
        self._stream_next_chunk_at = time.perf_counter()
        while not self._stream_stop.is_set() and not self._closed:
            try:
                # Ditto's online window needs future context.  Accumulate a full
                # window before running the first step; padding the tail of every
                # step makes each utterance start with roughly 0.4 s of silence.
                if len(carry) < CHUNK_WINDOW:
                    nxt = self._stream_q.get(timeout=CHUNK_PERIOD if self.pacing else 0.02)
                    carry = np.concatenate((carry, np.asarray(nxt, dtype=np.float32)))
                if len(carry) == 0:
                    continue
            except queue.Empty:
                carry = np.zeros(CHUNK_STEP, dtype=np.float32)
            chunk = np.zeros(CHUNK_WINDOW, dtype=np.float32)
            take = min(CHUNK_STEP, len(carry))
            chunk[:min(CHUNK_WINDOW, len(carry))] = carry[:CHUNK_WINDOW]
            carry = carry[take:]
            if self.pacing:
                delay = self._stream_next_chunk_at - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
            self._busy = True
            with self._lock:
                self._stream_audio_active = take > 0
            self._run_chunk(chunk)
            with self._lock:
                self._stream_pending_samples = max(0, self._stream_pending_samples - take)
                self._stream_audio_active = False
            self._stream_fed_samples += take
            self.feed_log.append((0, None, time.perf_counter()))
            if self.pacing:
                self._stream_next_chunk_at = max(
                    self._stream_next_chunk_at + CHUNK_PERIOD, time.perf_counter())
        self._busy = False

    def set_audiotype(self, audiotype: int) -> bool:
        """Ditto 无 audiotype 概念，no-op。动作线改走「源视频段切换」，不在本任务范围。"""
        log.info("[决策] Ditto 忽略 set_audiotype(%s)：动作线改走源视频段切换（未实现）", audiotype)
        return True

    def interrupt(self) -> bool:
        """非阻塞打断：置标志、清空排队的话语。不在说话时也返回 True。"""
        with self._lock:
            self._t_interrupt = time.perf_counter()
            self._interrupt_pending = True
            self._interrupt.set()
            dropped = _drain(self._queue)
            stream_dropped = 0
            if self._stream_active:
                while True:
                    try:
                        stream_dropped += len(self._stream_q.get_nowait())
                    except queue.Empty:
                        break
                self._stream_inflight_samples = CHUNK_STEP
                self._stream_pending_samples = max(0, self._stream_pending_samples - stream_dropped)
                self._stream_audio_active = False
        if dropped:
            log.info("[决策] 打断：丢弃排队中的 %d 句", dropped)
        if stream_dropped:
            log.info("[决策] 流打断：清除 %d 个采样，已喂块上界 %.3fs", stream_dropped, CHUNK_STEP / SAMPLE_RATE)
        return True

    def is_speaking(self) -> bool:
        """队列里有话 / 正在喂块 / 正在 flush / 正在等管线吐完，任一成立即 True。"""
        with self._lock:
            pending = self._stream_pending_samples
            active = self._stream_audio_active
        if self.stream_mode:
            return not self._stream_q.empty() or pending > 0 or active
        return not self._queue.empty() or self._busy_now()

    # —— 后台喂块 —————————————————————————————————————————
    def _loop(self) -> None:
        while True:
            item = self._queue.get()
            if item is _SENTINEL:
                return
            utt_id, pcm = item
            with self._lock:
                self._busy = True
            try:
                self._speak(utt_id, pcm)
            except Exception as e:  # noqa: BLE001  一句失败不能停掉整条线程
                log.error("[决策] 口播线程异常（utt %d）：%s", utt_id, e)
            finally:
                self._mark_idle()

    def _speak(self, utt_id: int, pcm: np.ndarray) -> None:
        self._interrupt.clear()
        if not self.warmup():
            return
        pcm = apply_utterance_fade_out(pcm, self.utterance_fade_out_ms)
        expected_frames = round(len(pcm) / SAMPLE_RATE * FPS)
        self._adapter.begin_sentence(expected_frames)
        chunks = list(iter_chunks(pcm, pre_pad=PRE_PAD))
        try:
            self._feed(utt_id, chunks)
            interrupted = self._interrupt.is_set()
            if interrupted:
                self._adapter.cancel_sentence()
            if self._interrupt.is_set() and self.interrupt_mode == "restart":
                self._restart()
            else:
                # Flush 只推进 SDK 滑窗；句子预算会丢弃音频尾部以外的边界帧。
                self._feed(utt_id, [np.zeros(CHUNK_WINDOW, np.float32)] * self.flush_chunks,
                           flushing=True)
                self._drain()
            self._settle_interrupt()
        finally:
            self._adapter.end_sentence()

    def _feed(self, utt_id: int, chunks, flushing: bool = False) -> int:
        """逐块按节奏喂。返回实际喂出的块数。打断只在块边界生效。"""
        t0 = time.perf_counter()
        fed = 0
        for idx, chunk in enumerate(chunks):
            if self._interrupt.is_set() or self._closed:
                break
            if self.pacing:
                due = t0 + fed * CHUNK_PERIOD
                delay = due - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
            if self._interrupt.is_set() or self._closed:
                break  # sleep 期间被打断：这一块也不喂
            self._run_chunk(chunk)
            self.feed_log.append((utt_id, (None if flushing else idx), time.perf_counter()))
            fed += 1
        return fed

    def _run_chunk(self, chunk: np.ndarray) -> None:
        sdk = self._sdk
        run_chunk = getattr(sdk, "run_chunk", None) if sdk is not None else None
        if run_chunk is None:
            log.error("[决策] SDK 没有 run_chunk，跳过一块")
            return
        try:
            run_chunk(chunk, chunksize=CHUNKSIZE)
        except Exception as e:  # noqa: BLE001
            log.error("[决策] run_chunk 失败：%s", e)
            return
        with self._lock:
            self.chunks_fed += 1

    def _drain(self) -> None:
        """等管线把已喂的块吐完：帧数追上，或距最后一帧超过 drain_timeout。"""
        target = self.chunks_fed * FRAMES_PER_CHUNK
        deadline = time.perf_counter() + max(self.drain_timeout, CHUNK_PERIOD)
        while time.perf_counter() < deadline:
            frames, last = self._adapter.snapshot()
            if frames >= target:
                return
            if last is not None and time.perf_counter() - last > self.drain_timeout:
                return
            time.sleep(0.01)

    def _restart(self) -> None:
        """打断模式 restart：close + 重新 setup，约 3.4 s，期间 is_speaking 仍为 True。"""
        log.info("[决策] 打断模式 restart：关闭并重建管线（约 %.1f s）", SETUP_COST_S)
        self._close_sdk()
        self.warmup()

    def _settle_interrupt(self) -> None:
        with self._lock:
            pending = self._interrupt_pending
            t_int = self._t_interrupt
            self._interrupt_pending = False
        if not pending or t_int is None:
            return
        _, last = self._adapter.snapshot()
        latency = (last if last is not None else time.perf_counter()) - t_int
        self.last_interrupt_latency = latency
        self.interrupt_latencies.append(latency)
        log.info("[决策] 打断延迟 %.3f s（信号到最后一帧）", latency)

    def _mark_idle(self) -> None:
        with self._lock:
            self.frames_out = self._adapter.frames
            self._busy = False

    def _busy_now(self) -> bool:
        with self._lock:
            return self._busy

    def _close_sdk(self) -> None:
        with self._lock:
            sdk, self._sdk = self._sdk, None
        _safe_close(sdk)


def _safe_close(sdk) -> None:
    close = getattr(sdk, "close", None)
    if close is None:
        return
    try:
        close()
    except Exception as e:  # noqa: BLE001
        log.warning("SDK close 失败：%s", e)


def _drain(q: queue.Queue) -> int:
    n = 0
    while True:
        try:
            q.get_nowait()
            n += 1
        except queue.Empty:
            return n


def sys_path():
    import sys
    return sys.path
