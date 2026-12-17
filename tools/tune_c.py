"""Tune Wiener c = clip(K * sigma / 0.004, 2, CMAX) across sets (frame 20, r=4)."""
import os, sys, numpy as np, sharpvid as sv, eval as ev
clips = sorted(f[:-4] for f in os.listdir("data/gt"))
G = {"nz": "gt", "cq": "gt", "ll": "llgt", "lh": "lhgt"}
combos = [(4, 32), (8, 64), (16, 128), (32, 256), (8, 32)]
for S in (sys.argv[1] if len(sys.argv) > 1 else "lh,ll,nz,cq").split(","):
    tot = {}
    for c in clips:
        gt = sv.read_frames(f"data/{G[S]}/{c}.mkv", 20, 0)[0][0]; fr, ri = sv.read_frames(f"data/{S}/{c}.mp4", 20, 4)
        st, sig = sv.align_stack(fr, ri, backward=False); sm, _ = sv.noise_map(st, fr[ri]); raw = ev.psnr(gt, fr[ri])
        tot.setdefault("mean", []).append(ev.psnr(gt, sv.adaptive_bilateral(sv.merge_1x(st), sm)) - raw)
        for K, cm in combos:
            cc = float(np.clip(K * sig / 0.004, 2, cm))
            for mp in (0.3,):
                w = sv.merge_wiener(st, sigma=sig, sigmap=sm, c=cc, mask_pow=mp)
                tot.setdefault(f"K{K}m{cm}", []).append(ev.psnr(gt, sv.adaptive_bilateral(w, sm)) - raw)
    print(S, " ".join(f"{k} {np.mean(v):+.2f}" for k, v in tot.items()), flush=True)
