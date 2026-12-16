import sys, numpy as np, cv2, sharpvid as sv, eval as ev
clip = sys.argv[1] if len(sys.argv) > 1 else "720p5994_stockholm_ter"; t = 20; r = 4
gts, _ = sv.read_frames(f"data/gt/{clip}.mkv", t, r)
frames, ri = sv.read_frames(f"data/{sys.argv[2] if len(sys.argv)>2 else "cq"}/{clip}.mp4", t, r)
gt = gts[ri]
print("per-frame raw PSNR vs own GT:", [round(ev.psnr(g, f), 2) for g, f in zip(gts, frames)])
stack, sig = sv.align_stack(frames, ri)
print("sigma", round(sig, 4))
for s in stack:
    print(s["i"], "aligned-vs-refGT %.2f" % ev.psnr(gt, s["aligned"]), "meanw %.3f fw %.2f" % (s["w"].mean(), s["fw"]))
m = sv.merge_1x(stack)
print("merge no sharpen %.2f  ssim %.3f" % (ev.psnr(gt, m), ev.ssim(gt, m)))
for a in (0.15, 0.3, 0.6):
    print(" sharpen", a, "%.2f" % ev.psnr(gt, sv.unsharp(m, a)))
eq = np.mean([s["aligned"] for s in stack], axis=0)
print("plain mean of aligned %.2f" % ev.psnr(gt, eq))
# oracle: average using flow computed on ground truth frames
gy = sv.luma(gt); acc = []
for g, f in zip(gts, frames):
    fl = sv.flow(gy, sv.luma(g)); acc.append(sv.warp(f, fl))
print("oracle-flow mean %.2f" % ev.psnr(gt, np.mean(acc, axis=0)))
