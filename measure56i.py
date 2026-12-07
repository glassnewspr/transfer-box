#!/usr/bin/env python3
"""MEASURE56I: mouth-vs-audio lag on the val56i run's ORIGINAL .ts segments.

Method (discussion-56 settled): per block, mouth-motion series (frame diff in
the mouth region, 25 fps) vs mid-band audio envelope (100 Hz), wide-window
cross-correlation (+/-1.5 s). Sign convention of the output:
  mouth_lag_ms > 0  => mouth moves AFTER the sound (what the user perceives
                       as "mouth slower than voice")
  mouth_lag_ms < 0  => mouth moves before the sound.
Blocks avoid +-8 s around the 3 pose switches (gesture spans carry no lip
sync). A block is only trusted when its peak corr is decent; the script
prints corr so the reader can judge.
"""
import os
import subprocess
import sys

import numpy as np

KEEP = sys.argv[1] if len(sys.argv) > 1 else "/root/keep56i"
FF = sys.argv[2] if len(sys.argv) > 2 else (
    "/usr/local/miniconda3/envs/ditto/lib/python3.10/site-packages/"
    "imageio_ffmpeg/binaries/ffmpeg-linux64-v4.2.2")
W, H = 176, 312
MR = (slice(115, 155), slice(92, 138))
FPS = 25

BLOCKS = [(20, 40), (45, 65), (70, 90), (95, 112), (135, 155), (160, 180),
          (185, 205), (210, 230), (262, 282), (287, 307), (312, 332),
          (337, 357)]


def run(cmd):
    return subprocess.run(cmd, check=True, capture_output=True, text=True)


def seg_path(i):
    return os.path.join(KEEP, "segment_%06d.ts" % i)


def decode_block(t0, t1, tag):
    i0, i1 = int(t0 // 2), int(np.ceil(t1 / 2))
    parts, bad = [], []
    for i in range(i0, i1):
        p = seg_path(i)
        if not os.path.isfile(p) or os.path.getsize(p) < 50000:
            bad.append(i)
        else:
            parts.append(p)
    if bad:
        return None, "bad/missing segments: %s" % bad
    cat = "/tmp/m56i_%s.ts" % tag
    with open(cat, "wb") as out:
        for p in parts:
            with open(p, "rb") as f:
                out.write(f.read())
    vraw = "/tmp/m56i_%s.raw" % tag
    try:
        run([FF, "-y", "-v", "error", "-i", cat, "-an",
             "-vf", "scale=%d:%d,format=gray" % (W, H),
             "-f", "rawvideo", vraw])
    except subprocess.CalledProcessError as e:
        tail = (e.stderr or "").strip().splitlines()[-3:]
        return None, "video decode failed rc=%d: %s" % (e.returncode, tail)
    a = np.fromfile(vraw, dtype=np.uint8)
    n = a.size // (W * H)
    vid = a[:n * W * H].reshape(n, H, W).astype(np.float32)
    araw = "/tmp/m56i_%s.f32" % tag
    try:
        run([FF, "-y", "-v", "error", "-i", cat, "-vn",
             "-af", "bandpass=f=1200:width_type=o:w=2",
             "-ar", "16000", "-ac", "1", "-f", "f32le", araw])
        mode = "bandpass1200"
    except subprocess.CalledProcessError:
        try:
            run([FF, "-y", "-v", "error", "-i", cat, "-vn",
                 "-ar", "16000", "-ac", "1", "-f", "f32le", araw])
            mode = "plain"
        except subprocess.CalledProcessError as e:
            tail = (e.stderr or "").strip().splitlines()[-3:]
            return None, "audio decode failed rc=%d: %s" % (e.returncode,
                                                             tail)
    aud = np.fromfile(araw, dtype=np.float32)
    return (vid, aud, mode), None


def envelope(aud):
    hop = 160  # 10 ms at 16 kHz -> 100 Hz
    m = len(aud) // hop
    x = aud[:m * hop].reshape(m, hop)
    return np.sqrt((x ** 2).mean(axis=1) + 1e-12)


def mouth_series(vid):
    d = np.abs(np.diff(vid[:, MR[0], MR[1]], axis=0)).mean(axis=(1, 2))
    return np.concatenate([[d[0]], d])  # back to frame count


def xcorr_lag(mser, env):
    m100 = np.repeat(mser, 4)  # 25 fps -> 100 Hz
    L = min(len(m100), len(env))
    m100, env = m100[:L], env[:L]
    # only score where the voice is active: weight by envelope energy
    act = env > max(0.01, 0.25 * env.max())
    if act.sum() < 200:
        return None, 0.0, float(act.mean())
    m = m100 - m100.mean()
    e = env - env.mean()
    best = (None, -9.0)
    for shift in range(-150, 151):
        if shift >= 0:
            a, b = m[:L - shift] if shift else m, e[shift:]
        else:
            a, b = m[-shift:], e[:L + shift]
        n = min(len(a), len(b))
        if n < 200:
            continue
        c = float(np.dot(a[:n], b[:n]) /
                  (np.linalg.norm(a[:n]) * np.linalg.norm(b[:n]) + 1e-9))
        if c > best[1]:
            best = (shift, c)
    # shift>0: mouth(t) matches env(t+shift) -> mouth LEADS by shift
    # mouth lag (mouth after sound) = -shift
    return -best[0] * 10, best[1], float(act.mean())


def main():
    print("MEASURE56I keep=%s" % KEEP)
    lags = []
    for bi, (t0, t1) in enumerate(BLOCKS):
        got, err = decode_block(t0, t1, "b%d" % bi)
        if err:
            print("block %4d-%4ds: SKIP %s" % (t0, t1, err))
            continue
        vid, aud, mode = got
        env = envelope(aud)
        lag, corr, actfrac = xcorr_lag(mouth_series(vid), env)
        print("block %4d-%4ds: frames=%d audio=%.1fs mode=%s active=%.2f "
              "mouth_lag_ms=%s corr=%.3f"
              % (t0, t1, len(vid), len(aud) / 16000.0, mode, actfrac,
                 ("%+d" % lag) if lag is not None else "n/a", corr))
        if lag is not None and corr >= 0.15:
            lags.append(lag)
    if lags:
        arr = np.array(lags, dtype=float)
        print("SUMMARY trusted_blocks=%d lag_ms min=%+d max=%+d spread=%d "
              "median=%+d mean=%+.1f"
              % (len(arr), arr.min(), arr.max(), arr.max() - arr.min(),
                 int(np.median(arr)), arr.mean()))
    else:
        print("SUMMARY no trusted blocks")


if __name__ == "__main__":
    main()
