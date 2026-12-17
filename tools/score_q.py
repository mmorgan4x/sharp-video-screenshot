"""Sharpness-weight exponent: shake set (lucky ref) and nz (no regression)."""
import os, sys, numpy as np, sharpvid as sv, eval as ev
clips = sorted(f[:-4] for f in os.listdir("data/gt"))
Q = [float(x) for x in sys.argv[1].split(",")]
for S in sys.argv[2].split(","):
    tot = {}
    for c in clips:
        for t in ((14, 20, 26) if S == "mb" else (20,)):
            fr, ri = sv.read_frames(f"data/{S}/{c}.mp4", t, 6)
            gts, _ = sv.read_frames(f"data/gt/{c}.mkv", t, 6)
            li = sv.sharpest_index(fr, ri, 2) if S == "mb" else ri
            tot.setdefault("raw", []).append(ev.psnr(gts[ri], fr[ri])); tot.setdefault("lucky", []).append(ev.psnr(gts[li], fr[li]))
            for q in Q:
                sv.SHARP_Q = q
                tot.setdefault(f"q{q:g}", []).append(ev.psnr(gts[li], sv.enhance(fr, li, 1)[0]))
    b = np.mean(tot["raw"])
    print(S, f"raw {b:.2f} |", " ".join(f"{k} {np.mean(v)-b:+.2f}" for k, v in tot.items() if k != "raw"), flush=True)
