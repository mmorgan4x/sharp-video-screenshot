"""Side-by-side crops for the README.
python viz.py CLIP VIDEO_PATH OUT.png [cx cy size zoom]"""
import sys, numpy as np, cv2, sharpvid as sv, eval as ev
clip, path, outp = sys.argv[1:4]
gts, _ = sv.read_frames(f"data/gt/{clip}.mkv", 20, 4); fr, ri = sv.read_frames(path, 20, 4); gt = gts[4]
ours, _ = sv.enhance(fr, ri, 1)
ims = {"paused frame": fr[ri], "OpenCV temporal NLM": ev.nlm_multi(fr, ri), "ours": ours, "original": gt}
cx, cy = (float(sys.argv[4]), float(sys.argv[5])) if len(sys.argv) > 5 else ev.busiest_point(gt)
size = int(sys.argv[6]) if len(sys.argv) > 6 else 140; zoom = int(sys.argv[7]) if len(sys.argv) > 7 else 3
labels = [k if k == "original" else f"{k} {ev.psnr(gt, v):.1f} dB" for k, v in ims.items()]
cv2.imwrite(outp, ev.crop_strip(list(ims.values()), labels, cx, cy, size, zoom)); print(outp)
