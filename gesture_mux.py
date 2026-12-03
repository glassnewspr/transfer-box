"""Optional gesture clip insertion wrapper for video sinks."""
from __future__ import annotations

import logging
import os
import threading

import numpy as np

log = logging.getLogger("livebiz.gesture_mux")


class GestureMux:
    def __init__(self, inner_sink, config: dict | None = None):
        self.inner = inner_sink
        cfg = (config or {}).get("gesture", config or {})
        self.clips = list(cfg.get("clips", []))
        self.crossfade_frames = int(cfg.get("crossfade_frames", 12))
        self.seam_mode = str(cfg.get("seam_mode", "identical"))
        self.fps = float(cfg.get("fps", 25))
        self.max_duration_s = float(cfg.get("max_duration_s", 10))
        self.audio_wait_grace_s = float(cfg.get("audio_wait_grace_s", 2))
        if self.crossfade_frames < 0:
            raise ValueError("gesture.crossfade_frames must be non-negative")
        self._lock = threading.RLock()
        self._frames: list[np.ndarray] = []
        self._index = 0
        self._fade_left = 0
        self._fade_total = 0
        self._fade_in_left = 0
        self._fade_in_total = 0
        self._entry_frame: np.ndarray | None = None
        self._last_clip: np.ndarray | None = None
        self._playing = False
        self._cut_requested = False
        self._disabled: set[str] = set()
        self._current_path = ""
        self._current_duration_s = 0.0
        self._duration_cache: dict[str, float] = {}
        self._finish_reason = ""
        self._from_bridge = self._to_bridge = None
        self._tail_bridge_pending = False
        self._variant_path = ""
        self._plays = self._dropped = self._cuts = 0

    def _probe_duration(self, path: str) -> float:
        if path in self._duration_cache:
            return self._duration_cache[path]
        duration = 0.0
        try:
            import cv2
            cap = cv2.VideoCapture(path)
            frame_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            cap.release()
            if frame_count > 0 and fps > 0:
                duration = frame_count / fps
        except Exception:
            pass
        self._duration_cache[path] = duration
        return duration

    def _decode(self, path: str, shape: tuple[int, ...]) -> list[np.ndarray]:
        if path in self._disabled or not os.path.exists(path):
            if path not in self._disabled:
                log.warning("gesture clip missing: %s", path)
                self._disabled.add(path)
            return []
        try:
            import cv2
            cap = cv2.VideoCapture(path)
            frames = []
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                if rgb.shape != shape:
                    rgb = cv2.resize(rgb, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)
                frames.append(np.asarray(rgb, dtype=np.uint8))
            cap.release()
            if not frames:
                raise ValueError("no video frames")
            return frames
        except Exception as exc:
            log.warning("cannot decode gesture clip %s: %s", path, exc)
            self._disabled.add(path)
            return []

    def trigger(self, from_ref=None, to_ref=None, from_pose="a", to_pose="a") -> bool:
        with self._lock:
            if self._playing or self._fade_left > 0 or not self.clips:
                return False
            path = self.clips[self._index % len(self.clips)]
            self._index += 1
            suffix = "_%s%s" % (from_pose, to_pose)
            root, ext = os.path.splitext(path)
            variant = root + suffix + ext
            if os.path.exists(variant):
                path = variant
            else:
                log.warning("gesture variant missing, fallback clip=%s variant=%s", path, variant)
            self._variant_path = path
            # Decode is deferred until a real engine frame establishes dimensions.
            self._pending_path = path
            self._current_path = path
            self._current_duration_s = self._probe_duration(path)
            self._playing = True
            self._cut_requested = False
            self._from_ref, self._to_ref = from_ref, to_ref
            self._from_pose, self._to_pose = from_pose, to_pose
            self._tail_bridge_pending = False
            self._bridge_emitted = False
            self._clip_pos = 0
            return True

    def cut(self) -> None:
        with self._lock:
            if self._playing:
                if self.seam_mode == "identical":
                    self._frames = []
                    self._tail_bridge_pending = self._to_bridge is not None
                    self._playing = bool(self._tail_bridge_pending)
                    if not self._playing:
                        self._finish_reason = "cut"
                        self._log_end()
                else:
                    self._cut_requested = True
                self._cuts += 1

    def timeout(self) -> None:
        with self._lock:
            if self._playing or self._fade_left > 0:
                self._playing = False
                self._cut_requested = False
                self._frames = []
                self._fade_left = 0
                self._fade_total = 0
                self._finish_reason = "timeout"
                self._log_end()

    def is_playing(self) -> bool:
        with self._lock:
            return self._playing or self._fade_left > 0

    def audio_wait_timeout_s(self) -> float:
        with self._lock:
            duration = self._current_duration_s or self.max_duration_s
            return duration + self.audio_wait_grace_s

    def _begin_fade_out(self, reason: str) -> None:
        self._playing = False
        self._cut_requested = False
        self._frames = []
        self._fade_left = self.crossfade_frames if self._last_clip is not None else 0
        self._fade_total = self._fade_left
        self._finish_reason = reason
        if self._fade_left == 0:
            self._log_end()

    def _log_end(self) -> None:
        if self._finish_reason:
            log.info("gesture playback end clip=%s reason=%s", self._current_path, self._finish_reason)
            self._finish_reason = ""

    def stats(self) -> dict:
        with self._lock:
            return {"plays": self._plays, "dropped_engine_frames": self._dropped, "cuts": self._cuts}

    def write_frame(self, frame, fmt: str = "rgb") -> None:
        with self._lock:
            arr = np.asarray(frame)
            finish_after_write = False
            if getattr(self, "_playing", False) and not self._frames and not self._tail_bridge_pending:
                path = getattr(self, "_pending_path", "")
                self._frames = self._decode(path, arr.shape)
                if not self._frames:
                    self._playing = False
                else:
                    self._plays += 1
                    if not self._current_duration_s and self.fps > 0:
                        self._current_duration_s = len(self._frames) / self.fps
                    self._entry_frame = arr.copy()
                    self._last_clip = self._entry_frame
                    if self.seam_mode == "identical":
                        self._from_bridge = self._load_ref(getattr(self, "_from_ref", None), arr.shape)
                        self._to_bridge = self._load_ref(getattr(self, "_to_ref", None), arr.shape)
                        if self._from_bridge is None and self._to_bridge is not None:
                            self._from_bridge = self._entry_frame
                        if self._to_bridge is None and self._from_bridge is not None:
                            self._to_bridge = self._entry_frame
                    self._fade_in_left = self.crossfade_frames
                    self._fade_in_total = self.crossfade_frames
                    log.info("gesture playback start clip=%s variant=%s seam_mode=%s frames=%d", path, self._variant_path, self.seam_mode, len(self._frames))
            out = arr
            emitted_clip = False
            emitted_entry_bridge = False
            if self.seam_mode == "identical" and self._playing and self._from_bridge is not None and not self._bridge_emitted:
                out = self._entry_frame if self._entry_frame is not None else self._from_bridge
                if self._frames:
                    self._frames.pop(0)
                self._bridge_emitted = True
                self._clip_pos = 1
                emitted_clip = True
                emitted_entry_bridge = True
                self._last_clip = out
                self._dropped += 1
            elif self.seam_mode == "identical" and self._tail_bridge_pending:
                out = self._to_bridge if self._to_bridge is not None else arr
                self._tail_bridge_pending = False
                emitted_clip = True
                finish_after_write = True
            if self._playing and not emitted_entry_bridge:
                if self.seam_mode == "identical" and self._bridge_emitted and self._clip_pos == 0:
                    out = self._from_bridge
                    self._clip_pos += 1
                    self._last_clip = out
                    self._dropped += 1
                    emitted_clip = True
                else:
                    if self._cut_requested:
                        self._begin_fade_out("cut")
                    elif self._frames:
                        clip_frame = self._frames.pop(0)
                        if self.seam_mode == "identical":
                            if self._clip_pos == 0 and self._from_bridge is not None:
                                clip_frame = self._from_bridge
                            elif len(self._frames) == 0 and self._to_bridge is not None:
                                clip_frame = self._to_bridge
                        self._clip_pos += 1
                        out = clip_frame
                        if self.seam_mode != "identical" and self._fade_in_left > 0 and self._entry_frame is not None:
                            done = self._fade_in_total - self._fade_in_left + 1
                            alpha = done / self._fade_in_total
                            out = np.asarray(self._entry_frame * (1.0 - alpha) + clip_frame * alpha,
                                             dtype=np.uint8)
                            self._fade_in_left -= 1
                        self._last_clip = out
                        self._dropped += 1
                        emitted_clip = True
                        if not self._frames:
                            if self.seam_mode == "identical":
                                self._tail_bridge_pending = self._to_bridge is not None
                                if not self._tail_bridge_pending:
                                    self._begin_fade_out("natural")
                            else:
                                self._begin_fade_out("natural")

            if self.seam_mode != "identical" and not emitted_clip and self._fade_left > 0 and self._last_clip is not None:
                done = self._fade_total - self._fade_left + 1
                alpha = done / self._fade_total
                out = np.asarray(self._last_clip * (1.0 - alpha) + arr * alpha, dtype=np.uint8)
                self._fade_left -= 1
                if self._fade_left == 0:
                    self._log_end()
            elif not self._playing:
                if not emitted_clip:
                    out = arr
            self.inner.write_frame(out, fmt=fmt)
            if finish_after_write:
                self._playing = False
                self._log_end()

    def _load_ref(self, path, shape):
        if not path:
            return None
        try:
            import cv2
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("unreadable image")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            if image.shape != shape:
                image = cv2.resize(image, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)
            return np.asarray(image, dtype=np.uint8)
        except Exception as exc:
            log.warning("cannot load gesture seam ref %s: %s", path, exc)
            return None

    def write_audio(self, pcm_bytes: bytes) -> None:
        self.inner.write_audio(pcm_bytes)

    def close(self) -> None:
        self.inner.close()
