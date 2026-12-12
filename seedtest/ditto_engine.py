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
diag_log = logging.getLogger("livebiz.diag56")
import os
import queue
from collections import deque
import subprocess
import threading
import contextvars
import time
from abc import ABC, abstractmethod

import numpy as np

log = logging.getLogger("livebiz.ditto")
diag_log = logging.getLogger("livebiz.diag56")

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
_FRAME_TOKEN = contextvars.ContextVar("livebiz_frame_token", default=None)


def current_frame_token():
    return _FRAME_TOKEN.get()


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
        token = _FRAME_TOKEN.set((self.owner, self.frames - 1))
        try:
            self.sink.write_frame(img, fmt)
        except Exception as e:  # noqa: BLE001  出口出错不能拖垮管线线程
            log.error("[决策] 帧出口写入失败（第 %d 帧）：%s", self.frames, e)
        finally:
            _FRAME_TOKEN.reset(token)

    def close(self) -> None:
        pass  # SDK close 时会调 writer.close()；sink 的寿命由引擎管，这里不动

    def snapshot(self):
        with self._lock:
            return self.frames, self.last_frame_at


# —— 映射连续性诊断（音画修复方案 A 补强 5.3/5.5）————————————————————————
ANCHOR_DIAG_EVERY = 25     # 每多少块打一行


class _AnchorMapDiag:
    """「帧数 ↔ 5×块数」映射连续性的纯计数器。

    每喂一块记一个观测点（取喂入前时刻），只读引擎的计数；统计量存在本对象里，
    不碰引擎任何行为状态。纪元基准一变（soft_reset 重记）统计自动清零重算。

      actual_frames_delta = adapter.frames - epoch_frame_base
      expected            = 5 × (chunks_fed - epoch_chunk_base)
      diff                = actual_frames_delta - expected   （= 负的在途帧数 D）
      max_abs_diff        本纪元 |diff| 最大值
      max_jump            本纪元相邻观测点（相邻两块）|diff 变化| 最大值
      win_max_jump        上一行日志之后这一窗内的 max_jump（不被纪元起步爬坡盖住）
    """

    def __init__(self, every: int = ANCHOR_DIAG_EVERY):
        self.every = max(1, int(every))
        self._epoch = None
        self._clear()

    def _clear(self) -> None:
        self.n = 0
        self.frames = 0
        self.chunks_fed = 0
        self.actual_frames_delta = 0
        self.expected = 0
        self.diff = 0
        self.max_abs_diff = 0
        self.max_jump = 0
        self.win_max_jump = 0
        self.diff_min = 0
        self.diff_max = 0

    def observe(self, frame_base: int, chunk_base: int, frames: int, chunks_fed: int):
        """记一个观测点。到了该打日志的点（纪元第 1 块、之后每 every 块）返回字段 dict，否则 None。"""
        epoch = (int(frame_base), int(chunk_base))
        if epoch != self._epoch:
            self._epoch = epoch
            self._clear()
        actual = int(frames) - epoch[0]
        expected = FRAMES_PER_CHUNK * (int(chunks_fed) - epoch[1])
        diff = actual - expected
        if self.n == 0:
            self.diff_min = self.diff_max = diff
        else:
            jump = abs(diff - self.diff)
            self.max_jump = max(self.max_jump, jump)
            self.win_max_jump = max(self.win_max_jump, jump)
            self.diff_min = min(self.diff_min, diff)
            self.diff_max = max(self.diff_max, diff)
        self.max_abs_diff = max(self.max_abs_diff, abs(diff))
        self.frames, self.chunks_fed = int(frames), int(chunks_fed)
        self.actual_frames_delta, self.expected, self.diff = actual, expected, diff
        self.n += 1
        if self.n == 1 or self.n % self.every == 0:
            fields = self.fields()
            self.win_max_jump = 0
            return fields
        return None

    def fields(self) -> dict:
        """最近一个观测点的字段快照（不改统计）。"""
        frame_base, chunk_base = self._epoch if self._epoch is not None else (0, 0)
        return {
            "epoch_frame_base": frame_base, "epoch_chunk_base": chunk_base, "n": self.n,
            "chunks_fed": self.chunks_fed, "frames": self.frames,
            "actual_frames_delta": self.actual_frames_delta, "expected": self.expected,
            "diff": self.diff, "max_abs_diff": self.max_abs_diff, "max_jump": self.max_jump,
            "win_max_jump": self.win_max_jump, "diff_min": self.diff_min, "diff_max": self.diff_max,
        }


# —— tape 存储 ————————————————————————————————————————————
class _TapeRing:
    """tape 样本存储：float32 环形缓冲，取代原先「每样本一个 Python float」的 deque。

    read 是整段切片拷贝，耗时只与读取长度有关，与缓冲大小、读取位置无关（原 deque + islice
    要从左端逐个走到读取位置）。保留多少样本不归这里管：淘汰仍由
    DittoEngine._record_tape_block 按 _tape_capacity 决定，soft_reset 垫零可以暂时超过它，
    所以缓冲不够时按倍数扩。不自带锁，调用方须持 DittoEngine._tape_lock。
    """

    __slots__ = ("_buf", "_head", "_len")

    def __init__(self, values=(), reserve=0):
        self._buf = np.empty(reserve, dtype=np.float32)   # reserve：预留样本数，免得运行中扩容
        self._head = 0                       # 最老样本在 _buf 里的下标
        self._len = 0                        # 现存样本数
        self.extend(values)

    def __len__(self):
        return self._len

    def append(self, value):
        self.extend((value,))

    def extend(self, values):
        if isinstance(values, np.ndarray):
            # 原 deque 存的是 tolist() 得到的 Python float（双精度），读出时再转回 float32。
            # 写入时做同一趟往返，读回的比特与原实现一致（只有 signaling NaN 会因此变 quiet）。
            with np.errstate(invalid="ignore"):
                values = values.reshape(-1).astype(np.float64).astype(np.float32)
        else:
            values = np.fromiter(values, dtype=np.float32)   # 与原 read_tape 读出时同一个转换
        n = len(values)
        if n == 0:
            return
        if self._len + n > len(self._buf):
            self._grow(self._len + n)
        size = len(self._buf)
        tail = (self._head + self._len) % size
        first = min(n, size - tail)
        self._buf[tail:tail + first] = values[:first]
        self._buf[:n - first] = values[first:]
        self._len += n

    def _grow(self, need):
        buf = np.empty(max(need, 2 * len(self._buf)), dtype=np.float32)
        buf[:self._len] = self.read(0, self._len)
        self._buf, self._head = buf, 0

    def discard_left(self, n):
        """丢掉最老的 n 个样本（等价于 n 次 deque.popleft）。"""
        if n > self._len:
            raise IndexError("discard %d from a tape of %d samples" % (n, self._len))
        if n > 0:
            self._head = (self._head + n) % len(self._buf)
            self._len -= n

    def read(self, offset, n):
        """现存样本里第 offset 个起的 n 个，返回新的 float32 数组（拷贝，不是缓冲的视图）。"""
        if offset < 0 or n < 0 or offset + n > self._len:
            raise ValueError("tape read offset=%d n=%d outside %d stored samples"
                             % (offset, n, self._len))
        if n == 0:
            return np.empty(0, dtype=np.float32)
        size = len(self._buf)
        i = (self._head + offset) % size
        first = min(n, size - i)
        if first == n:
            return self._buf[i:i + n].copy()
        return np.concatenate((self._buf[i:], self._buf[:n - first]))


# —— 引擎 —————————————————————————————————————————————————
class DittoEngine:
    """StreamSDK 的调度器侧封装。方法签名与 EngineClient 完全一致。"""

    # tape / 账本保留秒数。tape 淘汰与账本淘汰是 _record_tape_block 里两处独立的循环，
    # 现行版各写一个「10 秒」（SAMPLE_RATE * 10 样本 / FPS * 10 帧）；两者必须同步放大，
    # 否则账本查得到的帧 tape 里已经没有音频（或反过来），照样静音。
    TAPE_RETAIN_SECONDS = 10                 # 现行值（deterministic_anchor 关）
    TAPE_RETAIN_SECONDS_ANCHORED = 60        # deterministic_anchor 开：在途帧数 D 可到约 1500 帧
    # 类级默认 = 现行值：不走 __init__ 的裸引擎（测试 / 取证模拟用 __new__ 造）行为不变。
    _ledger_retention_frames = FPS * TAPE_RETAIN_SECONDS

    @classmethod
    def _tape_retention(cls, deterministic_anchor: bool):
        """返回 (tape 保留样本数, 账本保留帧数)。开关关：160000 / 250；开关开：960000 / 1500。"""
        seconds = cls.TAPE_RETAIN_SECONDS_ANCHORED if deterministic_anchor else cls.TAPE_RETAIN_SECONDS
        return SAMPLE_RATE * seconds, FPS * seconds

    def __init__(self, cfg: dict, sdk_factory=None, sink: FrameSink = None, tts=None,
                 flush_chunks: int = 2, drain_timeout: float = 0.5):
        eng = cfg["engine"]
        self._diag_enabled = bool((cfg.get("diag") or {}).get("enabled", False))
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
        # 音画修复方案 A：账本确定性锚定开关（ditto.deterministic_anchor，默认关 = 旧快照锚定）
        self._deterministic_anchor = bool(ditto_cfg.get("deterministic_anchor", False))
        self._anchor_diag = _AnchorMapDiag()
        self.sdk_factory = sdk_factory or self._default_factory
        self.sink = sink or NullSink()
        self.tts = tts
        self.flush_chunks = flush_chunks
        self.drain_timeout = drain_timeout

        self._sdk = None
        self._adapter = _FrameAdapter(self.sink)
        self._adapter.owner = self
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
        self._diag_dropped_samples = 0
        self._stream_audio_active = False
        self._stream_next_chunk_at = None
        self._tape_start = 0
        self._tape_end = 0
        # 方案 A 扩容补丁：开关开 → tape 60 s / 账本 1500 帧；开关关 → 现行 10 s / 250 帧。
        self._tape_capacity, self._ledger_retention_frames = self._tape_retention(
            self._deterministic_anchor)
        # 缓冲一次配够，运行中不扩容：最多同时存 容量 + soft_reset 垫的 16000 + 一块（先追加后淘汰）。
        self._tape = _TapeRing(reserve=self._tape_capacity + 16000 + CHUNK_STEP)
        self._tape_lock = threading.RLock()
        self._frame_ledger = deque()
        self._ledger_frame_count = 0
        self._tape_range_warnings = 0

        # 观测（测试与上层评估用）
        self.feed_log = []                   # (utt_id, chunk_idx, perf_counter)
        self.frames_out = 0
        self.chunks_fed = 0
        self.last_interrupt_latency = None
        self.interrupt_latencies = []

        self._worker = threading.Thread(target=self._loop, name="ditto-feed", daemon=True)
        self._worker.start()
        atexit.register(self.close)

        # TASK56C P1：soft_reset 用的纪元基准（初始化为 0，warmup/soft_reset 时更新）
        self._epoch_frame_base = 0
        self._epoch_chunk_base = 0
        # 保存 cfg 引用供 soft_reset 读配置
        self._cfg = cfg

    def _maybe_reseed_for_seed_lock(self):
        """若 DITTO_SEED_LOCK 环境变量已设，setup 前重播种 RNG（仅此用途）。"""
        seed_str = os.environ.get("DITTO_SEED_LOCK", "")
        if not seed_str:
            return
        try:
            seed = int(seed_str)
        except ValueError:
            log.warning("[seed_lock] DITTO_SEED_LOCK='%s' 不是整数，跳过重播种", seed_str)
            return
        log.info("[seed_lock] reseeded RNG with seed=%d before setup", seed)
        np.random.seed(seed)
        try:
            import torch
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        except Exception:  # noqa: BLE001
            pass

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
            self._maybe_reseed_for_seed_lock()
            setup(self.reference, self.output_path, **setup_kwargs)
            sdk.writer = self._adapter
        except Exception as e:  # noqa: BLE001
            log.error("[决策] Ditto 管线建立失败：%s（调度继续，后续口播都会失败）", e)
            return False
        with self._lock:
            if self._sdk is None:
                self._sdk = sdk
                # warmup 成功时记录纪元基准（冷启动时 adapter.frames=0, chunks_fed=0）
                self._epoch_frame_base = 0
                self._epoch_chunk_base = 0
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

    def soft_reset(self, join_timeout: float = None) -> dict:
        """
        软复位本引擎（仅当非活跃且流线程已死时）。

        步骤：
        1. 前置断言：流线程真死（is_alive 查）、_stream_q/pending 非空 ERROR+清
        2. 先清 SDK 各级队列积压（记录清掉的数量）
        3. audio2motion_queue.put(None, timeout=2)
        4. 逐个 join SDK worker，总期限 join_timeout
        5. 任一 worker 仍活 → 绝不 setup，返回失败
        6. setup + 接回 adapter + 查 worker_exception
        7. 账本锁下清空 + tape 垫 16000 零样本 + 记纪元基准
        8. 返回结构化结果

        参数：
            join_timeout: join SDK 线程总期限（秒），None 则用配置默认值

        返回：
            {
                "success": bool,
                "reason": str | None,
                "queue_cleared": int,
                "samples_cleared": int,
                "setup_success": bool,
                "worker_exception": str | None,
                "elapsed_s": float,
                "epoch_frame_base": int,
                "epoch_chunk_base": int,
            }
        """
        t_start = time.perf_counter()
        cfg = getattr(self, "_cfg", None) or {}  # 测试时可能没 cfg
        if join_timeout is None:
            join_timeout = cfg.get("pose_rotate", {}).get("fresh_reset_join_timeout_s", 10.0)

        result = {
            "success": False,
            "reason": None,
            "queue_cleared": 0,
            "samples_cleared": 0,
            "setup_success": False,
            "worker_exception": None,
            "elapsed_s": 0.0,
            "epoch_frame_base": 0,
            "epoch_chunk_base": 0,
        }

        # 1. 前置断言：流线程真死（is_alive 查）
        with self._lock:
            thread = self._stream_thread
        if thread is not None and thread.is_alive():
            result["reason"] = "stream thread alive"
            result["elapsed_s"] = time.perf_counter() - t_start
            log.error("[soft_reset] 流线程仍存活，拒绝复位")
            return result

        # 2. _stream_q/pending 非空记 ERROR 并清掉
        queue_cleared = 0
        samples_cleared = 0
        try:
            while True:
                item = self._stream_q.get_nowait()
                if isinstance(item, np.ndarray):
                    samples_cleared += len(item)
                else:
                    samples_cleared += len(np.asarray(item, dtype=np.float32))
                queue_cleared += 1
        except queue.Empty:
            pass

        if queue_cleared > 0:
            log.error("[soft_reset] _stream_q 非空，清掉 %d 项（%d 样本）", queue_cleared, samples_cleared)

        # 3. 清 SDK 队列积压并记录计数（全部 6 个队列）
        sdk = self._sdk
        queue_cleared_sdk = 0
        sdk_queue_names = ["audio2motion_queue", "motion_stitch_queue", "warp_f3d_queue",
                          "decode_f3d_queue", "putback_queue", "writer_queue"]
        sdk_queues = {}
        for qname in sdk_queue_names:
            q = getattr(sdk, qname, None) if sdk is not None else None
            if q is not None:
                sdk_queues[qname] = q
        # 统计并清空所有 SDK 队列（只对真实 Queue 调用 get_nowait）
        # Mock 对象不计数，因为不会实际积压
        for qname, sdk_queue in sdk_queues.items():
            if isinstance(sdk_queue, queue.Queue):
                try:
                    while True:
                        sdk_queue.get_nowait()
                        queue_cleared_sdk += 1
                except queue.Empty:
                    pass
        if queue_cleared_sdk > 0:
            log.info("[soft_reset] SDK 队列积压共 %d 项，已清空", queue_cleared_sdk)

        # 4. 向所有 SDK 队列 put(None)，逐个超时 2 秒
        # 注意：只对真实 Queue 调用 put(None) with timeout，Mock 对象直接 put
        for qname, sdk_queue in sdk_queues.items():
            if sdk_queue is not None:
                if isinstance(sdk_queue, queue.Queue):
                    try:
                        sdk_queue.put(None, timeout=2)
                    except queue.Full:
                        log.error("[soft_reset] SDK 队列 %s put(None) 超时，放弃复位", qname)
                        result["reason"] = f"sdk queue {qname} put timeout"
                        result["elapsed_s"] = time.perf_counter() - t_start
                        return result
                else:
                    # Mock 对象：直接 put，不阻塞
                    sdk_queue.put(None)

        # 5. 逐个 join SDK worker，总期限 join_timeout
        thread_list = getattr(sdk, "thread_list", None) if sdk is not None else None
        if thread_list is None:
            log.error("[soft_reset] SDK 无 thread_list，无法复位")
            result["reason"] = "sdk missing thread_list"
            result["elapsed_s"] = time.perf_counter() - t_start
            return result

        # 记录开始时间，逐个 join
        join_deadline = time.perf_counter() + join_timeout
        alive_workers = []
        for i, th in enumerate(thread_list):
            remaining = join_deadline - time.perf_counter()
            if remaining <= 0:
                alive_workers.append(f"worker_{i}")
                continue
            th.join(timeout=remaining)
            if th.is_alive():
                alive_workers.append(f"worker_{i}")

        if alive_workers:
            log.error("[soft_reset] %d 个 worker 仍存活（join 超时），拒绝 setup", len(alive_workers))
            result["reason"] = f"workers alive: {', '.join(alive_workers)}"
            result["elapsed_s"] = time.perf_counter() - t_start
            return result

        # 6. setup + 接回 adapter + 查 worker_exception
        setup_success, setup_reason = self._soft_reset_setup(sdk)
        if not setup_success:
            result["reason"] = f"setup failed: {setup_reason}"
            result["elapsed_s"] = time.perf_counter() - t_start
            return result

        # 查 worker_exception
        worker_ex = getattr(sdk, "worker_exception", None)
        if worker_ex is not None:
            log.error("[soft_reset] SDK worker_exception 非空： %s", worker_ex)
            result["worker_exception"] = str(worker_ex)
            result["reason"] = "sdk worker exception"
            result["elapsed_s"] = time.perf_counter() - t_start
            return result

        # 7. 账本锁下清空 + tape 垫 16000 零样本 + 记纪元基准
        with self._tape_lock:
            # 清空账本
            self._frame_ledger.clear()
            # tape 垫 16000 零样本（1 秒）
            self._tape_ring().extend([0.0] * 16000)
            self._tape_end += 16000
            # 纪元基准：当前 adapter.frames 和 chunks_fed
            self._epoch_frame_base = self._adapter.frames
            self._epoch_chunk_base = self.chunks_fed

        log.info("[soft_reset] 成功：帧基准=%d, 块基准=%d, 耗时=%.3f s",
                 self._epoch_frame_base, self._epoch_chunk_base,
                 time.perf_counter() - t_start)

        result["success"] = True
        result["queue_cleared"] = queue_cleared
        result["samples_cleared"] = samples_cleared
        result["queue_cleared_sdk"] = queue_cleared_sdk
        result["sdk_queues_cleared"] = {qname: True for qname in sdk_queue_names if qname in sdk_queues}
        result["setup_success"] = True
        result["elapsed_s"] = time.perf_counter() - t_start
        result["epoch_frame_base"] = self._epoch_frame_base
        result["epoch_chunk_base"] = self._epoch_chunk_base
        return result

    def _soft_reset_setup(self, sdk):
        """内部方法：执行 setup 并接回 adapter。返回 (success, reason_or_none)。"""
        try:
            setup = getattr(sdk, "setup", None)
            if setup is None:
                return False, "sdk missing setup"
            setup_kwargs = {}
            if self.sampling_timesteps is not None:
                setup_kwargs["sampling_timesteps"] = self.sampling_timesteps
            self._maybe_reseed_for_seed_lock()
            setup(self.reference, self.output_path, **setup_kwargs)
            sdk.writer = self._adapter
            return True, None
        except Exception as e:  # noqa: BLE001
            log.error("[soft_reset] setup 失败：%s", e)
            return False, str(e)

    def get_epoch_frame_base(self) -> int:
        """返回纪元帧基准（启动时的 adapter.frames）。"""
        return getattr(self, "_epoch_frame_base", 0)

    def get_epoch_chunk_base(self) -> int:
        """返回纪元块基准（启动时的 chunks_fed）。"""
        return getattr(self, "_epoch_chunk_base", 0)

    def get_adapter_frame_count(self) -> int:
        """返回当前 adapter.frames（单调累计）。"""
        return self._adapter.frames

    def get_chunks_fed(self) -> int:
        """返回当前 chunks_fed（单调累计）。"""
        return self.chunks_fed

    def get_valid_clip_len(self) -> int:
        """
        返回 valid_clip_len。
        尝试从 SDK 读取，读不到则用配置默认值 10。
        """
        sdk = self._sdk
        if sdk is not None:
            try:
                return sdk.audio2motion.valid_clip_len
            except AttributeError:
                pass
        cfg = getattr(self, "_cfg", None) or {}
        return cfg.get("gesture", {}).get("valid_clip_len_fallback", 10)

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
                if len(carry) == 0:
                    carry = np.zeros(CHUNK_STEP, dtype=np.float32)
            take = min(CHUNK_STEP, len(carry))
            consumed = np.zeros(CHUNK_STEP, dtype=np.float32)
            consumed[:take] = carry[:take]
            chunk = np.zeros(CHUNK_WINDOW, dtype=np.float32)
            chunk[:min(CHUNK_WINDOW, len(carry))] = carry[:CHUNK_WINDOW]
            carry = carry[take:]
            if self.pacing:
                delay = self._stream_next_chunk_at - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
            self._busy = True
            with self._lock:
                self._stream_audio_active = take > 0
            if self._deterministic_anchor:
                # 方案 A：与 soft_reset「清账本 + 重记纪元基准」同一把账本锁，算帧号与记账不可分割。
                with self._tape_lock:
                    frame_start = self._anchored_frame_start()
                    self._record_tape_block(consumed, frame_start, frame_start + FRAMES_PER_CHUNK)
            else:
                frame_start = self._adapter.snapshot()[0]
                self._record_tape_block(consumed, frame_start, frame_start + FRAMES_PER_CHUNK)
            if self._diag_enabled:
                self._diag_anchor_map()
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
        if self._diag_enabled:
            self._diag_anchor_map(final=True)

    def _anchored_frame_start(self) -> int:
        """方案 A 确定性锚定：即将喂入的这一块在本纪元内对应的首帧号。

        必须在 _run_chunk 之前调用：此刻 chunks_fed 还是「本块喂入前」的值（成功喂入后
        才在 _run_chunk 里 +1），chunks_fed - 纪元块基准 正好是本块在纪元内从 0 起的序号 n，
        本块对应第 5n…5n+4 帧。只读，不改任何状态。
        """
        return self._epoch_frame_base + (self.chunks_fed - self._epoch_chunk_base) * FRAMES_PER_CHUNK

    def _diag_anchor_map(self, final: bool = False) -> None:
        """映射连续性诊断日志（livebiz.diag56，受 diag.enabled 控制）：只读计数、只打日志。

        每块在喂入前记一个观测点，纪元第 1 块与之后每 25 块打一行（reason=start/periodic）；
        流线程退出时把最后一个观测点再打一行（reason=stop）。出任何错只告警，不影响喂块。
        """
        try:
            diag = self._anchor_diag
            if final:
                if diag.n == 0:
                    return
                reason, fields = "stop", diag.fields()
            else:
                fields = diag.observe(self._epoch_frame_base, self._epoch_chunk_base,
                                      self._adapter.snapshot()[0], self.chunks_fed)
                if fields is None:
                    return
                reason = "start" if fields["n"] == 1 else "periodic"
            diag_log.info(
                "event=anchor_map reason=%s engine_id=%d anchor=%d epoch_frame_base=%d "
                "epoch_chunk_base=%d n=%d chunks_fed=%d frames=%d actual_frames_delta=%d "
                "expected=%d diff=%d max_abs_diff=%d max_jump=%d win_max_jump=%d "
                "diff_min=%d diff_max=%d",
                reason, id(self), int(self._deterministic_anchor), fields["epoch_frame_base"],
                fields["epoch_chunk_base"], fields["n"], fields["chunks_fed"], fields["frames"],
                fields["actual_frames_delta"], fields["expected"], fields["diff"],
                fields["max_abs_diff"], fields["max_jump"], fields["win_max_jump"],
                fields["diff_min"], fields["diff_max"])
        except Exception:  # noqa: BLE001  诊断不能拖垮喂块线程
            log.warning("anchor_map diag failed (ignored, feed path unaffected)", exc_info=True)

    def _tape_ring(self) -> _TapeRing:
        """取 tape 存储，调用方须持 _tape_lock。

        不走 __init__ 的裸引擎（测试 / 取证模拟用 __new__ 造）手工设的是 deque：第一次用到时
        原样搬进 _TapeRing，它们不改一行就走同一条读写路径。
        """
        tape = self._tape
        if not isinstance(tape, _TapeRing):
            tape = self._tape = _TapeRing(tape)
        return tape

    def _record_tape_block(self, samples, frame_start, frame_end):
        samples = np.asarray(samples, dtype=np.float32).reshape(-1)
        with self._tape_lock:
            tape = self._tape_ring()
            start = self._tape_end
            tape.extend(samples)
            self._tape_end += len(samples)
            # 淘汰：超出 _tape_capacity 的最老样本一次丢掉（原为逐样本 popleft，结果相同）。
            excess = self._tape_end - self._tape_start - self._tape_capacity
            if excess > 0:
                tape.discard_left(excess)
                self._tape_start += excess
            if frame_end > frame_start:
                self._frame_ledger.append((frame_start, frame_end, start, self._tape_end))
                self._ledger_frame_count = max(self._ledger_frame_count, frame_end)
                while (self._frame_ledger
                       and self._frame_ledger[0][1] < frame_start - self._ledger_retention_frames):
                    self._frame_ledger.popleft()

    def tape_range_for_frame(self, frame_index):
        frame_index = int(frame_index)
        with self._tape_lock:
            for f0, f1, s0, s1 in self._frame_ledger:
                if f0 <= frame_index < f1:
                    frames = f1 - f0
                    a = s0 + (s1 - s0) * (frame_index - f0) // frames
                    b = s0 + (s1 - s0) * (frame_index - f0 + 1) // frames
                    return a, b
        return None

    def read_tape(self, start, end):
        start, end = int(start), int(end)
        with self._tape_lock:
            if start < self._tape_start or end > self._tape_end or end < start:
                self._tape_range_warnings += 1
                log.warning("tape range unavailable start=%d end=%d retained=[%d,%d)",
                            start, end, self._tape_start, self._tape_end)
                return np.zeros(max(0, end - start), dtype=np.float32)
            return self._tape_ring().read(start - self._tape_start, end - start)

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
