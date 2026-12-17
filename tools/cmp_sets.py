"""Mean PSNR per set for pipeline variants. PYTHONPATH=. python tools/cmp_sets.py [sets] [frames]
Variants are set via env V (comma list of: fixed20, adaptive, wiener_nlf)."""
import os, sys, numpy as np, sharpvid as sv, eval as ev
sets = (sys.argv[1] if len(sys.argv) > 1 else "nz,cq,ll,lh").split(",")
ts = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "20").split(",")]
clips = sorted(f[:-4] for f in os.listdir("data/gt"))
gtdir = {"nz": "gt", "cq": "gt", "ll": "llgt", "lh": "lhgt"}
for S in sets:
    tot = {}
    for c in clips:
        for t in ts:
            gt = sv.read_frames(f"data/{gtdir[S]}/{c}.mkv", t, 0)[0][0]
            fr, ri = sv.read_frames(f"data/{S}/{c}.mp4", t, 4)
            st, sig = sv.align_stack(fr, ri, backward=False)
            sm, _ = sv.noise_map(st, fr[ri])
            w0 = sv.merge_wiener(st, sigma=sig); w1 = sv.merge_wiener(st, sigma=sig, sigmap=sm)
            res = {"raw": fr[ri], "w+fixed20": sv.spatial_denoise(w0, 20), "wnlf+fixed20": sv.spatial_denoise(w1, 20)}
            for k, lo in ((8, 8), (8, 12), (12, 8), (12, 12), (6, 14), (10, 16)):
                res[f"k{k}f{lo}"] = sv.adaptive_bilateral(w1, sm, k, lo=lo)
            for k, v in res.items(): tot.setdefault(k, []).append(ev.psnr(gt, v))
    base = np.mean(tot["raw"])
    print(f"{S}: raw {base:.2f} | " + " ".join(f"{k} {np.mean(v)-base:+.2f}" for k, v in tot.items() if k != "raw"), flush=True)
