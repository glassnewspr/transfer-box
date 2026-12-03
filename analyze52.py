#!/usr/bin/env python3
"""pose52 seam measurement, run ON the 4090 (ditto env python).
Reads /root/live_pose52.log + snapshot segment dirs (HLS dir is a sliding
window and only keeps the last few segments), decodes at low res, finds
frozen (HOLD/bridge) runs and measures the diff across each seam boundary,
plus audio RMS inside every clip window.
Usage: python analyze52.py LOG OUT SNAPDIR [SNAPDIR ...]
"""
import glob
import json
import os
import re
import subprocess
import sys

import numpy as np

try:
    import imageio_ffmpeg
    FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
except Exception:
    FFMPEG = "ffmpeg"

FPS = 25
W, H = 176, 312  # downscaled gray frames


def parse_log(path):
    plays = []  # (wall_ts, clip, frames)
    switches = 0
    pat_play = re.compile(
        r"gesture playback start clip=(\S+) variant=(\S+) seam_mode=(\S+) frames=(\d+)"
    )
    pat_ts = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d{3})")
    with open(path, errors="replace") as f:
        for line in f:
            if "pose switch done" in line:
                switches += 1
            m = pat_play.search(line)
            if m:
                ts = pat_ts.match(line)
                plays.append((ts.group(1) if ts else "?",
                              m.group(1), int(m.group(4))))
    return plays, switches


def list_segments(dirs):
    """Snapshot segment files, deduped by segment number, in order."""
    by_num = {}
    for d in dirs:
        for p in glob.glob(os.path.join(d, "segment_*.ts")):
            num = int(re.search(r"(\d+)\.ts$", p).group(1))
            by_num.setdefault(num, p)
    return [by_num[n] for n in sorted(by_num)]


def decode_segment(path):
    """Return (frames_gray_downscaled uint8 array [n,H,W], audio float32 @16k)."""
    cmd_v = [FFMPEG, "-v", "error", "-i", path, "-f", "rawvideo",
             "-pix_fmt", "gray", "-s", f"{W}x{H}", "-"]
    p = subprocess.run(cmd_v, capture_output=True)
    raw = p.stdout
    n = len(raw) // (W * H)
    frames = np.frombuffer(raw[: n * W * H], dtype=np.uint8).reshape(n, H, W)
    cmd_a = [FFMPEG, "-v", "error", "-i", path, "-f", "f32le",
             "-ac", "1", "-ar", "16000", "-"]
    p = subprocess.run(cmd_a, capture_output=True)
    audio = np.frombuffer(p.stdout, dtype=np.float32)
    return frames, audio


def main():
    log_path, out_path = sys.argv[1], sys.argv[2]
    snap_dirs = sys.argv[3:]
    plays, switches = parse_log(log_path)
    seg_files = list_segments(snap_dirs)
    print(f"plays={len(plays)} switches={switches} segments={len(seg_files)}")
    for ts, clip, fr in plays:
        print(f"  play {ts} {clip} frames={fr}")

    diffs = []          # mean abs diff between consecutive frames (float)
    audio_rms = []      # per 0.1s bin
    frame_times = []    # stream time of each frame (relative to first segment)
    t = 0.0
    total_frames = 0
    prev = None
    for path in seg_files:
        frames, audio = decode_segment(path)
        if len(frames) == 0:
            print(f"EMPTY {os.path.basename(path)}")
            continue
        nb = len(audio) // 1600
        for b in range(nb):
            chunk = audio[b * 1600:(b + 1) * 1600]
            audio_rms.append(float(np.sqrt(np.mean(chunk.astype(np.float64) ** 2))))
        for i, fr in enumerate(frames):
            frame_times.append(t + i / FPS)
            if prev is not None:
                diffs.append(float(np.mean(np.abs(
                    fr.astype(np.int16) - prev.astype(np.int16)))))
            prev = fr
        total_frames += len(frames)
        t += len(frames) / FPS

    diffs = np.array(diffs, dtype=np.float64)
    print(f"total_frames={total_frames} stream_s={t:.1f} diffs={len(diffs)}")
    print(f"diff max={diffs.max():.2f} p99={np.percentile(diffs, 99):.2f} "
          f"median={np.median(diffs):.2f}")

    # frozen runs: consecutive diffs < 0.75, length >= 6 frames
    frozen = diffs < 0.75
    runs = []
    i = 0
    while i < len(frozen):
        if frozen[i]:
            j = i
            while j < len(frozen) and frozen[j]:
                j += 1
            if j - i >= 6:
                runs.append((i, j - 1))  # diff indices; frames i..j+1 frozen
            i = j
        else:
            i += 1
    print(f"frozen_runs={len(runs)}")

    results = []
    for (a, b) in runs:
        # frames a..b+1 are the frozen block; seam-in diff = diffs[a-1],
        # seam-out diff = diffs[b+1]
        d_in = float(diffs[a - 1]) if a >= 1 else None
        d_out = float(diffs[b + 1]) if b + 1 < len(diffs) else None
        t0 = frame_times[a]
        t1 = frame_times[b + 1]
        i0, i1 = int(t0 * 10), int(t1 * 10)
        win = audio_rms[i0:max(i1, i0 + 1)]
        rms_max = max(win) if win else None
        results.append({
            "frames": [int(a), int(b + 1)],
            "stream_s": [round(t0, 2), round(t1, 2)],
            "seam_in_diff": None if d_in is None else round(d_in, 2),
            "seam_out_diff": None if d_out is None else round(d_out, 2),
            "audio_rms_max_in_window": None if rms_max is None else round(rms_max, 5),
        })
        print(f"run frames {a}-{b+1} t={t0:.2f}-{t1:.2f}s "
              f"seam_in={d_in if d_in is None else round(d_in, 2)} "
              f"seam_out={d_out if d_out is None else round(d_out, 2)} "
              f"audio_rms_max={rms_max if rms_max is None else round(rms_max, 5)}")

    order = np.argsort(diffs)[::-1][:15]
    print("top_diffs:")
    for idx in sorted(order):
        print(f"  frame {idx} t={frame_times[idx]:.2f}s diff={diffs[idx]:.2f}")

    with open(out_path, "w") as f:
        json.dump({
            "plays": len(plays), "switches": switches,
            "segments": len(seg_files), "total_frames": int(total_frames),
            "stream_s": round(t, 1),
            "diff_max": round(float(diffs.max()), 2),
            "frozen_runs": results,
        }, f, indent=1)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
