"""Alignment quality: warp GT neighbour with flow (computed on degraded input) vs GT reference.
Compares JS flows (out/flows/*.bin from dump_flow.mjs) with DIS (python)."""
import sys, numpy as np, cv2, sharpvid as sv, eval as ev
S, clip, gtset = sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "gt"
gts, _ = sv.read_frames(f"data/{gtset}/{clip}.mkv", 20, 4); fr, ri = sv.read_frames(f"data/{S}/{clip}.mp4", 20, 4)
h, w = gts[0].shape[:2]; ry = sv.luma(fr[ri]); sig = sv.temporal_noise_sigma(fr, ri)
pre = float(np.clip(0.7 + (sig - 0.004) / 0.01, 0.7, 2.0))
js, dis = [], []
for k in range(len(fr)):
    if k == ri: continue
    fj = np.fromfile(f"out/flows/{k}.bin", np.float32).reshape(h, w, 2)
    b = lambda a: cv2.GaussianBlur(a, (0, 0), pre)
    fd = sv.flow(b(ry), b(sv.luma(fr[k])), 1)
    B = 48; js.append(ev.psnr(gts[ri][B:-B, B:-B], sv.warp(gts[k], fj)[B:-B, B:-B])); dis.append(ev.psnr(gts[ri][B:-B, B:-B], sv.warp(gts[k], fd)[B:-B, B:-B]))
print(f"{clip[:20]:20s} pre {pre:.2f}  JS {np.mean(js):.2f}  DIS {np.mean(dis):.2f}  (per frame JS-DIS: {' '.join(f'{a-b:+.1f}' for a,b in zip(js,dis))})")
