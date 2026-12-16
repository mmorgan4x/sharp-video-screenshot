"""Side-by-side crops: python viz.py clip file_tag [cx cy] -> out/viz_<clip>_<tag>.png"""
import sys, numpy as np, cv2, sharpvid as sv, eval as ev
clip, tag = sys.argv[1], sys.argv[2]
gts, _ = sv.read_frames(f"data/gt/{clip}.mkv", 20, 4); fr, ri = sv.read_frames(f"data/sweep/{clip}_{tag}.mp4", 20, 4); gt = gts[4]
st, sig = sv.align_stack(fr, ri)
ims = {"paused frame": fr[ri], "mean": sv.merge_1x(st), "ours (wiener)": sv.merge_wiener(st, sigma=sig), "truth": gt}
if len(sys.argv) > 4: cx, cy = float(sys.argv[3]), float(sys.argv[4])
else: cx, cy = ev.busiest_point(gt)
size = int(sys.argv[5]) if len(sys.argv) > 5 else 200
rows = [ev.crop_strip(list(ims.values()), [f"{k} {ev.psnr(gt, v):.1f}dB" if k != "truth" else k for k, v in ims.items()], cx, cy, size, 2)]
cv2.imwrite(f"out/viz_{clip}_{tag}.png", np.vstack(rows)); print(f"out/viz_{clip}_{tag}.png")
