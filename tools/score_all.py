"""Default pipeline (sv.enhance) gain per synthetic set, frame 20."""
import os, sys, numpy as np, sharpvid as sv, eval as ev
G = {"nz": "gt", "cq": "gt", "ll": "llgt", "lh": "lhgt", "mo": "mogt"}
clips = sorted(f[:-4] for f in os.listdir("data/gt"))
for S in (sys.argv[1] if len(sys.argv) > 1 else "nz,cq,ll,lh").split(","):
    g = []
    for c in clips:
        t = 6 if S == "mo" else 20
        gt = sv.read_frames(f"data/{G[S]}/{c}.mkv", t, 0)[0][0]; fr, ri = sv.read_frames(f"data/{S}/{c}.mp4", t, 4)
        g.append(ev.psnr(gt, sv.enhance(fr, ri, 1)[0]) - ev.psnr(gt, fr[ri]))
    print(S, f"{np.mean(g):+.2f}", " ".join(f"{x:+.2f}" for x in g), flush=True)
