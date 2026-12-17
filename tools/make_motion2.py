"""Continuous motion-blur test set (realistic shutter smear).

Take every 2nd lossless frame (-> 25/30 fps). For output frame k (source 2k),
estimate the true motion to source 2k+1 on the clean frames (DIS), double it
(output velocity v), then integrate the exposure: average the sharp frame
warped by tau*frac*v for 16 tau in [-1/2, 1/2]. frac = shutter / frame time
(1.0 = full-frame shutter, typical for night video). Mild noise + H.264.
Truth = the sharp source frame.

  PYTHONPATH=. python tools/make_motion2.py [--frac 1.0] [--tag mv]
"""
import argparse, os, subprocess
import numpy as np, cv2
import sharpvid as sv

ap = argparse.ArgumentParser()
ap.add_argument("--frac", type=float, default=1.0)
ap.add_argument("--crf", type=int, default=20)
ap.add_argument("--noise", type=float, default=2.0)
ap.add_argument("--tag", default="mv")
a = ap.parse_args()
rng = np.random.default_rng(5)
os.makedirs(f"data/{a.tag}", exist_ok=True); os.makedirs(f"data/{a.tag}gt", exist_ok=True)
for f in sorted(os.listdir("data/gt")):
    clip = f[:-4]
    out, gto = f"data/{a.tag}/{clip}.mp4", f"data/{a.tag}gt/{clip}.mkv"
    if os.path.exists(out):
        continue
    fr, _ = sv.read_frames(f"data/gt/{clip}.mkv", 0, 10 ** 6)
    h, w = fr[0].shape[:2]
    enc = lambda path, args: subprocess.Popen(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{w}x{h}", "-r", "25", "-i", "-", *args, path], stdin=subprocess.PIPE)
    pi = enc(out, ["-c:v", "libx264", "-preset", "medium", "-crf", str(a.crf), "-pix_fmt", "yuv420p"])
    pg = enc(gto, ["-c:v", "ffv1", "-pix_fmt", "yuv444p"])
    for k in range(0, len(fr) - 1, 2):
        g, nxt = fr[k], fr[k + 1]
        v = 2 * sv.flow(sv.luma(g), sv.luma(nxt), 0)          # px per output frame
        acc = np.zeros_like(g)
        taus = np.linspace(-0.5, 0.5, 16)
        for tau in taus:
            acc += sv.warp(g, (tau * a.frac * v).astype(np.float32))
        b = acc / len(taus) + rng.normal(0, a.noise / 255, g.shape).astype(np.float32)
        pi.stdin.write(sv.to_u8(b).tobytes()); pg.stdin.write(sv.to_u8(g).tobytes())
    for p in (pi, pg):
        p.stdin.close(); p.wait()
    print(clip, flush=True)
