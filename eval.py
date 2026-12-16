"""Score sharpvid against lossless ground truth.

For each clip and target frame: PSNR / SSIM vs the original frame for
  1x (data/cq): raw paused frame, single-frame NL-means, temporal NL-means
                (OpenCV fastNlMeansDenoisingColoredMulti), ours
  2x (data/lr): bicubic, Lanczos, ours
Writes out/results.csv and prints a summary table.

  python eval.py [--clips a,b] [--frames 12,20,28] [-r 4] [--crops]
"""
from __future__ import annotations

import argparse
import csv
import os
import time

import cv2
import numpy as np

import sharpvid as sv

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "out")


def psnr(ref, img, data_range=1.0):
    mse = float(np.mean((ref.astype(np.float64) - img) ** 2))
    return 10 * np.log10(data_range ** 2 / max(mse, 1e-12))


def ssim(ref, img, data_range=1.0, channel_axis=2):
    """Standard SSIM (Gaussian 11x11, sigma 1.5), averaged over channels."""
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    vals = []
    for c in range(ref.shape[channel_axis]):
        x = ref[..., c].astype(np.float64); y = img[..., c].astype(np.float64)
        g = lambda a: cv2.GaussianBlur(a, (11, 11), 1.5)
        mx, my = g(x), g(y)
        sxx, syy, sxy = g(x * x) - mx * mx, g(y * y) - my * my, g(x * y) - mx * my
        m = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sxx + syy + c2))
        vals.append(m[5:-5, 5:-5].mean())
    return float(np.mean(vals))


def gt_frame(clip, t):
    frames, i = sv.read_frames(os.path.join(DATA, "gt", clip + ".mkv"), t, 0)
    return frames[i]


def score(img, ref, border=8):
    a = img[border:-border, border:-border]
    b = ref[border:-border, border:-border]
    a, b = np.clip(a, 0, 1), np.clip(b, 0, 1)
    return psnr(b, a, data_range=1.0), ssim(b, a, data_range=1.0, channel_axis=2)


def nlm_single(f):
    return cv2.fastNlMeansDenoisingColored(sv.to_u8(f), None, 5, 5, 7, 21).astype(np.float32) / 255


def nlm_multi(frames, ri, r=2):
    lo, hi = max(0, ri - r), min(len(frames), ri + r + 1)
    win = hi - lo
    if win % 2 == 0:
        hi -= 1
        win -= 1
    u8 = [sv.to_u8(f) for f in frames[lo:hi]]
    return cv2.fastNlMeansDenoisingColoredMulti(u8, ri - lo, win, None, 5, 5, 7, 21).astype(np.float32) / 255


def crop_strip(imgs, labels, cx, cy, size=160, zoom=2):
    tiles = []
    for im, lab in zip(imgs, labels):
        h, w = im.shape[:2]
        s = size * im.shape[1] // imgs[-1].shape[1]   # same scene area at any scale
        x0 = int(np.clip(cx * w - s // 2, 0, w - s)); y0 = int(np.clip(cy * h - s // 2, 0, h - s))
        c = sv.to_u8(im[y0:y0 + s, x0:x0 + s])
        c = cv2.resize(c, (size * zoom, size * zoom), interpolation=cv2.INTER_NEAREST)
        cv2.putText(c, lab, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(c, lab, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(c)
    return np.hstack(tiles)


def busiest_point(gt):
    """Centre of the most detailed region, for crops."""
    y = sv.luma(gt)
    e = cv2.GaussianBlur(np.abs(cv2.Laplacian(y, cv2.CV_32F)), (0, 0), 40)
    py, px = np.unravel_index(np.argmax(e), e.shape)
    return px / y.shape[1], py / y.shape[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default="")
    ap.add_argument("--frames", default="12,20,28")
    ap.add_argument("-r", "--radius", type=int, default=4)
    ap.add_argument("--modes", default="1x,2x")
    ap.add_argument("--crops", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--set1x", default="nz", help="cq | nz")
    ap.add_argument("--set2x", default="la", help="lr | la")
    a = ap.parse_args()
    clips = a.clips.split(",") if a.clips else sorted(f[:-4] for f in os.listdir(os.path.join(DATA, "gt")))
    ts = [int(t) for t in a.frames.split(",")]
    modes = a.modes.split(",")
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for clip in clips:
        for t in ts:
            gt = gt_frame(clip, t)
            if "1x" in modes:
                frames, ri = sv.read_frames(os.path.join(DATA, a.set1x, clip + ".mp4"), t, a.radius)
                t0 = time.time(); ours, _ = sv.enhance(frames, ri, 1); dt = time.time() - t0
                cands = {"raw": frames[ri], "nlm1": nlm_single(frames[ri]),
                         "nlm_multi": nlm_multi(frames, ri), "ours": ours}
                for k, im in cands.items():
                    p, s = score(im, gt)
                    rows.append(dict(clip=clip, t=t, mode="1x", method=k, psnr=p, ssim=s,
                                     sec=dt if k == "ours" else ""))
                if a.crops:
                    cx, cy = busiest_point(gt)
                    strip = crop_strip(list(cands.values()) + [gt], list(cands) + ["truth"], cx, cy)
                    cv2.imwrite(os.path.join(OUT, f"crop1x_{clip}_{t}{a.tag}.png"), strip)
            if "2x" in modes:
                frames, ri = sv.read_frames(os.path.join(DATA, a.set2x, clip + ".mp4"), t, a.radius)
                H, W = gt.shape[:2]
                t0 = time.time(); ours, _ = sv.enhance(frames, ri, 2); dt = time.time() - t0
                ours = ours[:H, :W]
                cands = {"bicubic": cv2.resize(frames[ri], (W, H), interpolation=cv2.INTER_CUBIC),
                         "lanczos": cv2.resize(frames[ri], (W, H), interpolation=cv2.INTER_LANCZOS4),
                         "ours": ours}
                for k, im in cands.items():
                    p, s = score(im, gt)
                    rows.append(dict(clip=clip, t=t, mode="2x", method=k, psnr=p, ssim=s,
                                     sec=dt if k == "ours" else ""))
                if a.crops:
                    cx, cy = busiest_point(gt)
                    strip = crop_strip(list(cands.values()) + [gt], list(cands) + ["truth"], cx, cy)
                    cv2.imwrite(os.path.join(OUT, f"crop2x_{clip}_{t}{a.tag}.png"), strip)
            print(".", end="", flush=True)
    print()
    path = os.path.join(OUT, f"results{a.tag}.csv")
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    # summary: mean per clip/mode/method
    from collections import defaultdict
    agg = defaultdict(list)
    for r in rows:
        agg[(r["mode"], r["clip"], r["method"])].append((r["psnr"], r["ssim"]))
    for mode in modes:
        meths = [m for (mo, c, m) in agg if mo == mode]
        meths = list(dict.fromkeys(meths))
        print(f"\n== {mode} [{a.set1x if mode == '1x' else a.set2x}]  PSNR dB / SSIM (mean of frames {a.frames}, r={a.radius})")
        print(f"{'clip':28s}" + "".join(f"{m:>18s}" for m in meths))
        tot = defaultdict(list)
        for clip in clips:
            line = f"{clip:28s}"
            for m in meths:
                v = np.mean(agg[(mode, clip, m)], axis=0)
                tot[m].append(v)
                line += f"{v[0]:10.2f} /{v[1]:.3f}"
            print(line)
        print(f"{'MEAN':28s}" + "".join(f"{np.mean(tot[m],axis=0)[0]:10.2f} /{np.mean(tot[m],axis=0)[1]:.3f}" for m in meths))
    secs = [r["sec"] for r in rows if r["sec"] != ""]
    print(f"\nours: {np.mean(secs):.1f}s per frame avg")


if __name__ == "__main__":
    main()
