"""Real motion-blur test set (subject + camera motion, consistent across frames).

Average N consecutive lossless frames (50/60 fps) into one output frame: that's
the exposure integrating real scene motion, i.e. genuine motion blur (N=3 ~ a
360-degree shutter at ~17-20 fps, N=2 ~ 25-30 fps). Truth for output frame k
is the sharp middle source frame. Mild noise + H.264 on top.

  PYTHONPATH=. python tools/make_motion.py [--n 3] [--crf 20] [--tag mo]
writes data/<tag>/<clip>.mp4 and data/<tag>gt/<clip>.mkv (sharp middles)
"""
import argparse, os, subprocess
import numpy as np
import sharpvid as sv

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=3)
ap.add_argument("--crf", type=int, default=20)
ap.add_argument("--noise", type=float, default=2.0)
ap.add_argument("--tag", default="mo")
a = ap.parse_args()
rng = np.random.default_rng(3)
os.makedirs(f"data/{a.tag}", exist_ok=True); os.makedirs(f"data/{a.tag}gt", exist_ok=True)
for f in sorted(os.listdir("data/gt")):
    clip = f[:-4]
    out, gto = f"data/{a.tag}/{clip}.mp4", f"data/{a.tag}gt/{clip}.mkv"
    if os.path.exists(out):
        continue
    fr, _ = sv.read_frames(f"data/gt/{clip}.mkv", 0, 10 ** 6)
    h, w = fr[0].shape[:2]
    enc = lambda path, args: subprocess.Popen(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{w}x{h}", "-r", "20", "-i", "-", *args, path], stdin=subprocess.PIPE)
    pi = enc(out, ["-c:v", "libx264", "-preset", "medium", "-crf", str(a.crf), "-pix_fmt", "yuv420p"])
    pg = enc(gto, ["-c:v", "ffv1", "-pix_fmt", "yuv444p"])
    for k in range(len(fr) // a.n):
        grp = fr[k * a.n:(k + 1) * a.n]
        b = np.mean(grp, axis=0) + rng.normal(0, a.noise / 255, grp[0].shape).astype(np.float32)
        pi.stdin.write(sv.to_u8(b).tobytes()); pg.stdin.write(sv.to_u8(grp[a.n // 2]).tobytes())
    for p in (pi, pg):
        p.stdin.close(); p.wait()
    print(clip, len(fr) // a.n, "frames", flush=True)
