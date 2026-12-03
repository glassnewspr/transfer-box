"""Non-blocking double Ditto engine holder for reference-image rotation."""
from __future__ import annotations

import copy
import logging
import sys
import threading

from .ditto_engine import DittoEngine, FrameSink

log = logging.getLogger("livebiz.pose_engine")


class _SelectingSink(FrameSink):
    def __init__(self, sink):
        self.sink = sink
        self.active = 0
        self._lock = threading.Lock()

    def select(self, index: int) -> None:
        with self._lock:
            self.active = index

    def write_frame(self, frame, fmt="rgb", *, index=None):
        with self._lock:
            if index is not None and index != self.active:
                return
        self.sink.write_frame(frame, fmt=fmt)

    def close(self):
        self.sink.close()


class PoseRotateEngine:
    """Expose the DittoEngine interface while keeping a warmed standby engine."""

    def __init__(self, cfg, sink, sdk_factory=None, tts=None):
        pose = cfg.get("pose_rotate") or {}
        self.enabled = bool(pose.get("enabled")) and len(pose.get("refs") or []) >= 2
        self.every_n_utterances = max(1, int(pose.get("every_n_utterances", 30)))
        self._cfg = cfg
        self._sink = _SelectingSink(sink)
        self._sdk_factory = sdk_factory
        self._tts = tts
        refs = list(pose.get("refs") or []) if self.enabled else [cfg["engine"]["ditto_reference_image_path"]]
        if self.enabled and len(refs) > 2:
            log.warning("pose_rotate supports 2 refs; ignoring extras: %s", refs[2:])
            refs = refs[:2]
        self._refs = refs
        self._engines = {}
        self._active = 0
        self._lock = threading.RLock()
        self._warm = set()
        self._warming = set()
        self.utterances = 0
        self._make(0)
        if self.enabled:
            self._make(1)
            warmed = self._engines[0].warmup() and self._engines[1].warmup()
            if warmed:
                self._warm.update((0, 1))
            print("pose both engines warmed refs=%s,%s" % (self._refs[0], self._refs[1]),
                  file=sys.stderr, flush=True)

    def _cfg_for(self, ref):
        out = copy.deepcopy(self._cfg)
        out["engine"]["ditto_reference_image_path"] = ref
        return out

    def _make(self, index):
        if index in self._engines:
            return self._engines[index]
        e = DittoEngine(self._cfg_for(self._refs[index % len(self._refs)]),
                        sdk_factory=self._sdk_factory, sink=_IndexedSink(self._sink, index), tts=self._tts)
        self._engines[index] = e
        return e

    def _warm_background(self, index, retire_index=None):
        try:
            if retire_index is not None:
                with self._lock:
                    previous = self._engines.pop(retire_index, None)
                    self._warm.discard(retire_index)
                if previous is not None:
                    previous.close()
            e = self._make(index)
            if e.warmup():
                with self._lock:
                    self._warm.add(index)
                log.info("pose standby warmed: ref=%s", self._refs[index % len(self._refs)])
            else:
                log.warning("pose standby warmup failed: ref=%s", self._refs[index % len(self._refs)])
        finally:
            with self._lock:
                self._warming.discard(index)

    def start_stream(self):
        self._sink.select(self._active)
        if not self._make(self._active).start_stream():
            return False
        return True

    def switch(self):
        if not self.enabled:
            return False
        nxt = (self._active + 1) % len(self._refs)
        with self._lock:
            if nxt not in self._warm:
                log.info("pose switch skipped: standby ref not warmed")
                return False
        old_engine = self._engines.get(self._active)
        old_ref = self._refs[self._active % len(self._refs)]
        new_ref = self._refs[nxt % len(self._refs)]
        print("pose switch begin old_ref=%s new_ref=%s utterances=%d" %
              (old_ref, new_ref, self.utterances), file=sys.stderr, flush=True)
        if old_engine is not None:
            old_engine.stop_stream()
        print("pose switch stopped old ref=%s utterances=%d" %
              (old_ref, self.utterances), file=sys.stderr, flush=True)
        with self._lock:
            self._active = nxt
            self._sink.select(nxt)
            self._warm.discard(nxt)
        print("pose switch flipped ref=%s utterances=%d" %
              (new_ref, self.utterances), file=sys.stderr, flush=True)
        standby = self._engines[nxt]
        if not standby.start_stream():
            log.warning("pose switch failed to start ref=%s", new_ref)
            return False
        print("pose switch started new ref=%s utterances=%d" %
              (new_ref, self.utterances), file=sys.stderr, flush=True)
        print("pose switch done ref=%s utterances=%d" %
              (new_ref, self.utterances), file=sys.stderr, flush=True)
        return True

    def say(self, *args, **kwargs):
        with self._lock:
            engine = self._engines[self._active]
        ok = engine.say(*args, **kwargs)
        if ok:
            self.utterances += 1
        return ok

    def __getattr__(self, name):
        return getattr(self._engines[self._active], name)

    def stop_stream(self):
        for e in list(self._engines.values()):
            e.stop_stream()

    def close(self):
        for e in list(self._engines.values()):
            e.close()


class _IndexedSink(FrameSink):
    def __init__(self, selector, index):
        self.selector, self.index = selector, index

    def write_frame(self, frame, fmt="rgb"):
        self.selector.write_frame(frame, fmt=fmt, index=self.index)
