"""Shake-blur: lucky reference + sharp-only merges."""
import os, sys, numpy as np, cv2, sharpvid as sv, eval as ev
S = sys.argv[1] if len(sys.argv) > 1 else "mb"
clips = sorted(f[:-4] for f in os.listdir("data/gt"))
tot = {}
def sel(st, frames, thr):
    sh = [sv.sharpness(cv2.GaussianBlur(sv.luma(s["img"]), (0, 0), 1.0)) for s in st]
    ref_s = max(sh)
    return [s for s, v in zip(st, sh) if v >= thr * ref_s or s["dist"] == 0]
for c in clips:
    for t in (14, 20, 26):
        fr, ri = sv.read_frames(f"data/{S}/{c}.mp4", t, 6)
        gts, _ = sv.read_frames(f"data/gt/{c}.mkv", t, 6)
        li = sv.sharpest_index(fr, ri, 2)
        st, sig = sv.align_stack(fr, li, backward=False); sm, _ = sv.noise_map(st, fr[li])
        res = {"raw": (fr[ri], ri), "lucky": (fr[li], li)}
        for p in (11, 20, 40):
            res[f"fba{p}"] = (sv.merge_fba(st, p=p), li)
        for thr in (0.8,):
            s2 = sel(st, fr, thr)
            res[f"sel{thr}_mean"] = (sv.merge_1x(s2), li)
            res[f"sel{thr}_mean+bil"] = (sv.adaptive_bilateral(sv.merge_1x(s2), sm), li)
            res[f"sel{thr}_fba20"] = (sv.merge_fba(s2, p=20), li)
        for k, (im, i) in res.items():
            tot.setdefault(k, []).append(ev.psnr(gts[i], im))
    print(c, flush=True)
base = np.mean(tot["raw"])
print(f"{S}: raw {base:.2f} | " + " ".join(f"{k} {np.mean(v) - base:+.2f}" for k, v in tot.items() if k != "raw"), flush=True)
