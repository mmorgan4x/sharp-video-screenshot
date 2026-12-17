"""Real-footage score (tools/real_score.py) for merge variants."""
import numpy as np, sharpvid as sv, eval as ev
import real_score as rs

def wK(K, cm):
    def f(fr, ri, st, sig, sm, w):
        c = float(np.clip(K * sig / 0.004, 2, cm))
        return sv.merge_wiener(st, sigma=sig, sigmap=sm, c=c)
    return f

def wc(c):
    return lambda fr, ri, st, sig, sm, w: sv.merge_wiener(st, sigma=sig, sigmap=sm, c=c)

rs.EXTRA.update({
    "wK32": wK(32, 256),
    "wc32": wc(32), "wc128": wc(128),
    "wc32+adapt": lambda fr, ri, st, sig, sm, w: sv.adaptive_bilateral(sv.merge_wiener(st, sigma=sig, sigmap=sm, c=32), sm),
    "mean+adapt": lambda fr, ri, st, sig, sm, w: sv.adaptive_bilateral(sv.merge_1x(st), sm),
    "mean+bil8": lambda fr, ri, st, sig, sm, w: sv.spatial_denoise(sv.merge_1x(st), 8),
})
rs.methods.__globals__["EXTRA"] = rs.EXTRA
rs.run()
