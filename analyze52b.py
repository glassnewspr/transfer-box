#!/usr/bin/env python3
"""pose52 refined seam measurement, run ON the 4090 (ditto env python).
Same clip-window method as pose51 (analyze50.py): clip windows = sustained
corner-diff > 0.05; audio RMS inside clips; top single-frame diffs with
transition profiles; plus HOLD-frame match against the two ref stills.
Usage: python analyze52b.py LOG OUT REFA REFB SNAPDIR [SNAPDIR ...]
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
# corner box: pose51 used rows 400:470, cols 10:60 at 270x480; scaled here
CR, CC = slice(260, 305), slice(7, 39)


def list_segments(dirs):
    by_num = {}
    for d in dirs:
        for p in glob.glob(os.path.join(d, "segment_*.ts")):
            num = int(re.search(r"(\d+)\.ts$", p).group(1))
            by_num.setdefault(num, p)
    return [by_num[n] for n in sorted(by_num)]


def decode_segment(path):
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


def load_image_gray(path):
    cmd = [FFMPEG, "-v", "error", "-i", path, "-f", "rawvideo",
           "-pix_fmt", "gray", "-s", f"{W}x{H}", "-"]
    p = subprocess.run(cmd, capture_output=True)
    raw = p.stdout
    return np.frombuffer(raw[: W * H], dtype=np.uint8).reshape(H, W).astype(np.int16)


def main():
    log_path, out_path = sys.argv[1], sys.argv[2]
    ref_a = load_image_gray(sys.argv[3])
    ref_b = load_image_gray(sys.argv[4])
    seg_files = list_segments(sys.argv[5:])
    print(f"segments={len(seg_files)}")

    frames_all, audio_all = [], []
    bounds = []  # first frame index of each segment
    total = 0
    for path in seg_files:
        frames, audio = decode_segment(path)
        bounds.append(total)
        total += len(frames)
        if len(frames) == 0:
            print(f"EMPTY {os.path.basename(path)}")
            continue
        frames_all.append(frames)
        audio_all.append(audio)
    frames = np.concatenate(frames_all).astype(np.int16)
    audio = np.concatenate(audio_all)
    n = len(frames)
    print(f"total_frames={n} stream_s={n / FPS:.1f}")
    print(f"segment_boundaries(frame idx)={bounds}")

    spf = 16000 // FPS
    arms = np.array([np.sqrt(np.mean(audio[i * spf:(i + 1) * spf] ** 2))
                     if (i + 1) * spf <= len(audio) else 0.0
                     for i in range(n)])
    d = np.abs(np.diff(frames, axis=0)).mean(axis=(1, 2))
    corner = np.abs(np.diff(frames[:, CR, CC], axis=0)).mean(axis=(1, 2))

    # top single-frame diffs with transition profiles
    top = np.argsort(d)[-8:][::-1]
    print("largest single-frame diffs (frame, t_s, diff, near_segment_boundary):",
          [(int(i), round(i / FPS, 2), round(float(d[i]), 1),
            any(abs(int(i) - b) <= 2 for b in bounds)) for i in top])
    c = int(top[0])
    lo, hi = max(0, c - 14), min(len(d), c + 16)
    print(f"diff profile around frame {c} (t={c / FPS:.2f}s):",
          [round(float(x), 1) for x in d[lo:hi]])
    c2 = int(top[1])
    lo, hi = max(0, c2 - 14), min(len(d), c2 + 16)
    print(f"diff profile around frame {c2} (t={c2 / FPS:.2f}s):",
          [round(float(x), 1) for x in d[lo:hi]])

    # clip windows: corner diff sustained > 0.05, >= 12 frames
    clip = corner > 0.05
    wins, s = [], None
    for i, f in enumerate(clip):
        if f and s is None:
            s = i
        if (not f or i == len(clip) - 1) and s is not None:
            if i - s >= 12:
                wins.append((s, i))
            s = None
    print("clip windows (frame range, t range):",
          [(a, b, round(a / FPS, 2), round(b / FPS, 2)) for a, b in wins] or "none")
    clip_info = []
    for a, b in wins:
        inside = arms[a:b + 1]
        loud = arms > 0.02
        onset = None
        for i in range(a, len(loud) - 5):
            if loud[i:i + 5].all():
                onset = round(i / FPS, 2)
                break
        print(f"  clip {a / FPS:.2f}-{b / FPS:.2f}s: max audio RMS inside = "
              f"{inside.max():.4f}, mean = {inside.mean():.4f}; "
              f"speech onset at/after clip start: {onset}s")
        clip_info.append({"frames": [int(a), int(b)],
                          "t": [round(a / FPS, 2), round(b / FPS, 2)],
                          "audio_rms_max": round(float(inside.max()), 4),
                          "audio_rms_mean": round(float(inside.mean()), 4),
                          "speech_onset_s": onset})

    # frozen runs + ref matching (HOLD frames should equal a ref still)
    frozen = d < 0.75
    runs = []
    i = 0
    while i < len(frozen):
        if frozen[i]:
            j = i
            while j < len(frozen) and frozen[j]:
                j += 1
            if j - i >= 6:
                runs.append((i, j - 1))
            i = j
        else:
            i += 1
    print(f"frozen_runs={len(runs)}")
    run_info = []
    for (a, b) in runs:
        blk = frames[a:b + 2].mean(axis=0)
        da = float(np.abs(blk - ref_a).mean())
        db = float(np.abs(blk - ref_b).mean())
        d_in = float(d[a - 1]) if a >= 1 else None
        d_out = float(d[b + 1]) if b + 1 < len(d) else None
        print(f"  run frames {a}-{b + 1} t={a / FPS:.2f}-{(b + 1) / FPS:.2f}s "
              f"seam_in={d_in if d_in is None else round(d_in, 2)} "
              f"seam_out={d_out if d_out is None else round(d_out, 2)} "
              f"match_refA={round(da, 2)} match_refB={round(db, 2)}")
        run_info.append({"frames": [int(a), int(b + 1)],
                         "seam_in": None if d_in is None else round(d_in, 2),
                         "seam_out": None if d_out is None else round(d_out, 2),
                         "match_refA": round(da, 2),
                         "match_refB": round(db, 2)})

    with open(out_path, "w") as f:
        json.dump({"total_frames": int(n), "segment_boundaries": bounds,
                   "top_diffs": [(int(i), round(float(d[i]), 1)) for i in top],
                   "clip_windows": clip_info, "frozen_runs": run_info}, f, indent=1)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
