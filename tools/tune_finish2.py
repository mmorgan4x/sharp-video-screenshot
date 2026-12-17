"""Finish variants on the robust mean: chroma-weighted denoise, residual shrinkage."""
import os, sys, numpy as np, cv2, sharpvid as sv, eval as ev

def ab1(img1, sm, k, lo, hi=40.0):
    """adaptive bilateral for one channel"""
    sc = np.clip(k * sm * 255, lo, hi); levels = np.geomspace(lo, hi, 6)
    outs = np.stack([cv2.bilateralFilter(img1.astype(np.float32), 9, L / 255.0, 3) for L in levels])
    li = np.clip(np.log(sc / lo) / np.log(hi / lo) * 5, 0, 5 - 1e-6); i0 = np.floor(li).astype(int); t = li - i0
    yy, xx = np.indices(sc.shape)
    return (1 - t) * outs[i0, yy, xx] + t * outs[i0 + 1, yy, xx]

def chroma(m, sm, kl, ll, kc, lc):
    ycc = cv2.cvtColor(m.astype(np.float32), cv2.COLOR_BGR2YCrCb)
    y = ab1(ycc[..., 0], sm, kl, ll)
    # chroma: bilateral guided by its own values, stronger
    cr = ab1(ycc[..., 1], sm, kc, lc); cb = ab1(ycc[..., 2], sm, kc, lc)
    return cv2.cvtColor(np.dstack([y, cr, cb]).astype(np.float32), cv2.COLOR_YCrCb2BGR)

def shrink(m, sm, kap):
    b = sv.adaptive_bilateral(m, sm)
    r = m - b
    e = cv2.GaussianBlur(np.sum(r * r, axis=2) / 3, (0, 0), 1.0)
    s2 = (kap * sm) ** 2 / 3
    keep = (e / (e + s2 + 1e-12))[..., None]
    return b + keep * r

VARS = {
    "base": lambda m, sm: sv.adaptive_bilateral(m, sm),
    "chr_l6f6_c16f12": lambda m, sm: chroma(m, sm, 6, 6, 16, 12),
    "chr_l4f4_c16f16": lambda m, sm: chroma(m, sm, 4, 4, 16, 16),
    "chr_l8f8_c24f20": lambda m, sm: chroma(m, sm, 8, 8, 24, 20),
    "shrink2": lambda m, sm: shrink(m, sm, 2.0),
    "shrink4": lambda m, sm: shrink(m, sm, 4.0),
}
mode = sys.argv[1]
if mode == "real":
    sys.argv = sys.argv[:1]
    import real_score as rs
    def methods(fr, ri):
        st, sig = sv.align_stack(fr, ri, backward=False); sm, _ = sv.noise_map(st, fr[ri]); m = sv.merge_1x(st)
        return {"raw": fr[ri], **{k: f(m, sm) for k, f in VARS.items()}}
    rs.run.__globals__["methods"] = methods
    rs.run(rs.CLIPS)
else:
    G = {"nz": "gt", "cq": "gt", "ll": "llgt", "lh": "lhgt"}
    clips = sorted(f[:-4] for f in os.listdir("data/gt"))
    for S in mode.split(","):
        tot = {}
        for c in clips:
            gt = sv.read_frames(f"data/{G[S]}/{c}.mkv", 20, 0)[0][0]; fr, ri = sv.read_frames(f"data/{S}/{c}.mp4", 20, 4)
            st, sig = sv.align_stack(fr, ri, backward=False); sm, _ = sv.noise_map(st, fr[ri]); m = sv.merge_1x(st); raw = ev.psnr(gt, fr[ri])
            for k, f in VARS.items(): tot.setdefault(k, []).append(ev.psnr(gt, f(m, sm)) - raw)
        print(S, " ".join(f"{k} {np.mean(v):+.2f}" for k, v in tot.items()), flush=True)
