import os, sys, numpy as np, sharpvid as sv, eval as ev
clips = sorted(f[:-4] for f in os.listdir("data/gt"))
for S in sys.argv[1].split(","):
    tot = {}
    for c in clips:
        for t in ((14, 20, 26) if S == "mb" else (20,)):
            fr, ri = sv.read_frames(f"data/{S}/{c}.mp4", t, 6)
            gts, _ = sv.read_frames(f"data/gt/{c}.mkv", t, 6)
            li = sv.sharpest_index(fr, ri, 2) if S == "mb" else ri
            tot.setdefault("raw", []).append(ev.psnr(gts[ri], fr[ri])); tot.setdefault("lucky", []).append(ev.psnr(gts[li], fr[li]))
            for q in (20, 40):
                sv.SHARP_Q = q
                st, sig = sv.align_stack(fr, li, backward=False); sm, tab = sv.noise_map(st, fr[li]); m = sv.merge_1x(st)
                tot.setdefault(f"q{q}_nofinish", []).append(ev.psnr(gts[li], m))
                tot.setdefault(f"q{q}_bil", []).append(ev.psnr(gts[li], sv.adaptive_bilateral(m, sm)))
                tot.setdefault(f"q{q}_bil_lo4", []).append(ev.psnr(gts[li], sv.adaptive_bilateral(m, sm, 8, lo=4)))
            tot.setdefault("sig", []).append(sig * 255)
    b = np.mean(tot["raw"])
    print(S, f"raw {b:.2f} |", " ".join(f"{k} {np.mean(v)-(0 if k=='sig' else b):+.2f}" for k, v in tot.items() if k != "raw"), flush=True)
