"""By-eye check on real footage (no ground truth): paused | ours | ours 2x-downscaled-view crops.
python realviz.py VIDEO FRAME OUT.png [cx cy size zoom]"""
import sys, numpy as np, cv2, sharpvid as sv, eval as ev
path, t, outp = sys.argv[1], int(sys.argv[2]), sys.argv[3]
fr, ri = sv.read_frames(path, t, 4)
ours, st = sv.enhance(fr, ri, 1)
ref = fr[ri]
print(f"noise est {sv.temporal_noise_sigma(fr, ri)*255:.2f}/255, mean robustness {np.mean([s['w'].mean() for s in st]):.2f}")
cx, cy = (float(sys.argv[4]), float(sys.argv[5])) if len(sys.argv) > 5 else ev.busiest_point(ref)
size = int(sys.argv[6]) if len(sys.argv) > 6 else 200; zoom = int(sys.argv[7]) if len(sys.argv) > 7 else 2
cv2.imwrite(outp, ev.crop_strip([ref, ours, ref], ["paused frame", "ours", "paused frame"], cx, cy, size, zoom)[:, : size * zoom * 2])
print(outp)
