import sys, numpy as np, sharpvid as sv, eval as ev
cases = [("720p5994_stockholm_ter", 12, 18), ("Johnny_1280x720_60", 12, 18), ("720p5994_stockholm_ter", 12, 23),
         ("720p5994_stockholm_ter", 0, 14), ("Johnny_1280x720_60", 0, 18), ("720p50_shields_ter", 0, 14)]
data = []
for clip, nz, crf in cases:
    gts, _ = sv.read_frames(f"data/gt/{clip}.mkv", 20, 4)
    fr, ri = sv.read_frames(f"data/sweep/{clip}_n{nz}_c{crf}.mp4", 20, 4)
    st, _ = sv.align_stack(fr, ri)
    data.append((clip, nz, crf, gts[4], fr[ri], st))
for c in [float(x) for x in sys.argv[1].split(",")]:
    g = []
    for clip, nz, crf, gt, raw, st in data:
        g.append(ev.psnr(gt, sv.merge_wiener(st, c=c)) - ev.psnr(gt, raw))
    print(f"c={c:6.1f} " + " ".join(f"{x:+.2f}" for x in g), flush=True)
print("mean-merge", " ".join(f"{ev.psnr(gt, sv.merge_1x(st)) - ev.psnr(gt, raw):+.2f}" for _,_,_,gt,raw,st in data))
