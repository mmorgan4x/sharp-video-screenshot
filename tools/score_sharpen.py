"""Post-sharpen (unsharp mask on luma) after the default pipeline: synthetic sets."""
import os, sys, numpy as np, cv2, sharpvid as sv, eval as ev
clips = sorted(f[:-4] for f in os.listdir("data/gt"))
G = {"nz": "gt", "cq": "gt", "ll": "llgt", "lh": "lhgt", "mb": "gt"}
def usm_luma(img, amt, rad):
    ycc = cv2.cvtColor(img.astype(np.float32), cv2.COLOR_BGR2YCrCb)
    y = ycc[..., 0]; ycc[..., 0] = y + amt * (y - cv2.GaussianBlur(y, (0, 0), rad))
    return np.clip(cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR), 0, 1)
for S in sys.argv[1].split(","):
    tot = {}
    for c in clips:
        t = 20
        fr, ri = sv.read_frames(f"data/{S}/{c}.mp4", t, 6)
        gts, _ = sv.read_frames(f"data/{G[S]}/{c}.mkv", t, 6)
        li = sv.sharpest_index(fr, ri, 2) if S == "mb" else ri
        o = sv.enhance(fr, li, 1)[0]; raw = ev.psnr(gts[ri], fr[ri])
        tot.setdefault("base", []).append(ev.psnr(gts[li], o) - raw)
        for amt in (0.3, 0.6, 1.0):
            for rad in (0.8, 1.5):
                tot.setdefault(f"a{amt}r{rad}", []).append(ev.psnr(gts[li], usm_luma(o, amt, rad)) - raw)
    print(S, " ".join(f"{k} {np.mean(v):+.2f}" for k, v in tot.items()), flush=True)
