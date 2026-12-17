"""Shake-blur set: compare merges. Truth = sharp frame at the reference index."""
import os, sys, numpy as np, cv2, sharpvid as sv, eval as ev
S = sys.argv[1] if len(sys.argv) > 1 else "mb"
P = [float(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "11").split(",")]
clips = sorted(f[:-4] for f in os.listdir("data/gt"))
tot = {}
for c in clips:
    for t in (14, 20, 26):
        fr, ri = sv.read_frames(f"data/{S}/{c}.mp4", t, 6)
        gts, _ = sv.read_frames(f"data/gt/{c}.mkv", t, 6)
        res = {}
        res["raw"] = (fr[ri], ri)
        st, sig = sv.align_stack(fr, ri, backward=False); sm, _ = sv.noise_map(st, fr[ri])
        res["mean+bil"] = (sv.adaptive_bilateral(sv.merge_1x(st), sm), ri)
        for p in P:
            res[f"fba{p:g}"] = (sv.merge_fba(st, p=p), ri)
        li = sv.sharpest_index(fr, ri, 2)
        res["lucky_raw"] = (fr[li], li)
        st2, sig2 = sv.align_stack(fr, li, backward=False); sm2, _ = sv.noise_map(st2, fr[li])
        res["lucky_mean+bil"] = (sv.adaptive_bilateral(sv.merge_1x(st2), sm2), li)
        for p in P:
            f = sv.merge_fba(st2, p=p)
            res[f"lucky_fba{p:g}"] = (f, li)
            res[f"lucky_fba{p:g}+bil"] = (sv.adaptive_bilateral(f, sm2), li)
        for k, (im, i) in res.items():
            tot.setdefault(k, []).append(ev.psnr(gts[i], im))
    print(c, flush=True)
base = np.mean(tot["raw"])
print(f"{S}: raw {base:.2f} | " + " ".join(f"{k} {np.mean(v) - base:+.2f}" for k, v in tot.items() if k != "raw"), flush=True)
