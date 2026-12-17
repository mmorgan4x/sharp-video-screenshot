"""Tune the bilateral finish on top of the robust mean merge: real (pseudo-truth) or synthetic sets."""
import os, sys, numpy as np, sharpvid as sv, eval as ev
VARS = [("bil0", None), ("k8f12", (8, 12)), ("k8f8", (8, 8)), ("k6f6", (6, 6)), ("k4f8", (4, 8)), ("k12f6", (12, 6)), ("k8f4", (8, 4))]
def apply(m, sm, v): return m if v is None else sv.adaptive_bilateral(m, sm, v[0], lo=v[1])
mode = sys.argv[1]
if mode == "real":
    sys.argv = sys.argv[:1]          # real_score reads its clip list from argv
    import real_score as rs
    rs.EXTRA.clear()
    def methods(fr, ri):
        st, sig = sv.align_stack(fr, ri, backward=False); sm, _ = sv.noise_map(st, fr[ri]); m = sv.merge_1x(st)
        return {"raw": fr[ri], **{k: apply(m, sm, v) for k, v in VARS}}
    rs.methods = methods; rs.run.__globals__["methods"] = methods
    rs.run(rs.CLIPS)
else:
    G = {"nz": "gt", "cq": "gt", "ll": "llgt", "lh": "lhgt"}
    clips = sorted(f[:-4] for f in os.listdir("data/gt"))
    for S in mode.split(","):
        tot = {}
        for c in clips:
            gt = sv.read_frames(f"data/{G[S]}/{c}.mkv", 20, 0)[0][0]; fr, ri = sv.read_frames(f"data/{S}/{c}.mp4", 20, 4)
            st, sig = sv.align_stack(fr, ri, backward=False); sm, _ = sv.noise_map(st, fr[ri]); m = sv.merge_1x(st); raw = ev.psnr(gt, fr[ri])
            for k, v in VARS: tot.setdefault(k, []).append(ev.psnr(gt, apply(m, sm, v)) - raw)
        print(S, " ".join(f"{k} {np.mean(v):+.2f}" for k, v in tot.items()), flush=True)
