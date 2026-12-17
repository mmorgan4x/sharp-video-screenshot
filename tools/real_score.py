"""Score methods on REAL footage without ground truth.

Pseudo-truth for frame t = per-pixel median of frames t-14..t-5 and t+5..t+14,
aligned to t with full-res DIS. Those frames are disjoint from the t-4..t+4
window the methods use, so their noise is independent of the inputs: smoothing
that erases real detail is penalised, and noise in the pseudo-truth only adds a
constant. Pixels where the far frames disagree (motion, occlusion, failed flow)
are masked out.

  PYTHONPATH=. python tools/real_score.py [clip,...]  -> PSNR (masked) per method
"""
import os, sys, numpy as np, cv2
import sharpvid as sv, eval as ev

CLIPS = (sys.argv[1].split(",") if len(sys.argv) > 1 and sys.argv[1] else
         ["data/real/Flickr-3097566670.mov", "data/real/Flickr-15871084283.mov", "data/real/fz150.mp4",
          "data/real/Flickr-2737951540.mov", "data/real/denver.mov", "data/real/Flickr-4922090070.mov",
          # added: dim indoor / early phone originals
          "data/real/Flickr-4986104084.mov", "data/real/Flickr-7609188524.mov", "data/real/Flickr-8622361249.mov",
          "data/real/Flickr-4890352557.mov", "data/real/Flickr-6236509891.mov", "data/real/Flickr-4761821418.mov",
          "data/real/Flickr-5268734883.mov"])
METHODS = os.environ.get("METHODS", "")
FAR_LO = int(os.environ.get("FAR_LO", "5"))   # pseudo-truth frames: |i - t| in [FAR_LO, FAR_LO + 9]
R_MAX = int(os.environ.get("R_MAX", "4"))     # widest window a method may use (must be < FAR_LO)


def load_all(p, lo, hi):
    return sv.read_frames(p, (lo + hi) // 2, (hi - lo) // 2)


def pseudo_truth(frames, ri):
    ref = frames[ri]; ry = sv.luma(ref)
    far = [i for i in range(len(frames)) if FAR_LO <= abs(i - ri) <= FAR_LO + 9]
    al = []
    for i in far:
        f = frames[i]
        fl = sv.flow(cv2.GaussianBlur(ry, (0, 0), 1.0), cv2.GaussianBlur(sv.luma(f), (0, 0), 1.0), 0)
        al.append(sv.warp(f, fl))
    al = np.stack(al)
    med = np.median(al, axis=0)
    # consistency: robust spread across far frames vs typical spread
    mad = np.median(np.abs(al - med), axis=0).mean(axis=2)
    mad = cv2.GaussianBlur(mad, (0, 0), 2)
    ok = mad < 1.5 * np.median(mad)
    ok = cv2.erode(ok.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    return med.astype(np.float32), ok, len(far)


def mpsnr(a, b, m):
    d = (np.clip(a, 0, 1) - b)[m]
    return 10 * np.log10(1 / max(float(np.mean(d * d)), 1e-12))


def methods(fr, ri):
    st, sig = sv.align_stack(fr, ri, backward=False)
    sm, _ = sv.noise_map(st, fr[ri])
    w = sv.merge_wiener(st, sigma=sig, sigmap=sm)
    out = {"raw": fr[ri], "wiener": w, "w+bil20": sv.spatial_denoise(w, 20), "w+bil10": sv.spatial_denoise(w, 10),
           "w+adapt": sv.adaptive_bilateral(w, sm), "mean": sv.merge_1x(st), "nlm_multi": ev.nlm_multi(fr, ri)}
    for k, f in EXTRA.items():
        out[k] = f(fr, ri, st, sig, sm, w)
    return out


EXTRA = {}   # other scripts can register variants: name -> f(fr, ri, st, sig, sm, w)


def run(clips=CLIPS, ts_per_clip=2):
    tot = {}
    for p in clips:
        cap = cv2.VideoCapture(p); n = 0
        while cap.grab(): n += 1
        cap.release()
        n = min(n, 90)
        span = FAR_LO + 9
        ts = np.linspace(span, n - span - 1, ts_per_clip).astype(int) if n >= 2 * span + 2 else []
        for t in ts:
            allf, ri = sv.read_frames(p, int(t), FAR_LO + 9)
            gt, ok, nf = pseudo_truth(allf, ri)
            win = allf[ri - R_MAX: ri + R_MAX + 1]
            res = methods(win, R_MAX)
            line = f"{os.path.basename(p)[:20]:20s} t{t:3d} mask {ok.mean():4.0%}"
            for k, v in res.items():
                s = mpsnr(v, gt, ok); tot.setdefault(k, []).append(s); line += f" {k} {s:.2f}"
            print(line, flush=True)
    base = np.mean(tot["raw"])
    print(f"MEAN raw {base:.2f} | " + " ".join(f"{k} {np.mean(v) - base:+.2f}" for k, v in tot.items() if k != "raw"), flush=True)
    return tot


if __name__ == "__main__":
    run()
