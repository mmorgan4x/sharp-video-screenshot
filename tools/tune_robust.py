"""Tune merge robustness (k, floor, temporal falloff, sharpness weight) on cached alignments."""
import os, sys, numpy as np, cv2, sharpvid as sv, eval as ev

def reweight(st, ri_img, sig, k, floor, fall, sharpw):
    out = []
    for s in st:
        if s["aligned"] is ri_img:
            out.append(s); continue
        old = sv.ROBUST_FLOOR; sv.ROBUST_FLOOR = floor
        w = sv.robustness(ri_img, s["aligned"], None, sig, k)
        sv.ROBUST_FLOOR = old
        fw = (s["fw"] * (1 + 0.05 * s["dist"]) if sharpw else 1.0) / (1 + fall * s["dist"])
        out.append({**s, "w": w * fw})
    return out

VARS = {"base": (3, 0.008, 0.05, True), "k2": (2, 0.008, 0.05, True), "k4": (4, 0.008, 0.05, True), "k6": (6, 0.008, 0.05, True),
        "f004": (3, 0.004, 0.05, True), "f012": (3, 0.012, 0.05, True), "fall0": (3, 0.008, 0.0, True), "fall15": (3, 0.008, 0.15, True),
        "nosharp": (3, 0.008, 0.05, False), "k4f012": (4, 0.012, 0.05, True)}

def variants(fr, ri):
    st, sig = sv.align_stack(fr, ri, backward=False); sm, _ = sv.noise_map(st, fr[ri])
    return {k: sv.adaptive_bilateral(sv.merge_1x(reweight(st, fr[ri], sig, *v)), sm) for k, v in VARS.items()}

mode = sys.argv[1]
if mode == "real":
    sys.argv = sys.argv[:1]
    import real_score as rs
    rs.run.__globals__["methods"] = lambda fr, ri: {"raw": fr[ri], **variants(fr, ri)}
    rs.run(rs.CLIPS)
else:
    G = {"nz": "gt", "cq": "gt", "ll": "llgt", "lh": "lhgt"}
    clips = sorted(f[:-4] for f in os.listdir("data/gt"))
    for S in mode.split(","):
        tot = {}
        for c in clips:
            gt = sv.read_frames(f"data/{G[S]}/{c}.mkv", 20, 0)[0][0]; fr, ri = sv.read_frames(f"data/{S}/{c}.mp4", 20, 4); raw = ev.psnr(gt, fr[ri])
            for k, v in variants(fr, ri).items(): tot.setdefault(k, []).append(ev.psnr(gt, v) - raw)
        print(S, " ".join(f"{k} {np.mean(v):+.2f}" for k, v in tot.items()), flush=True)
