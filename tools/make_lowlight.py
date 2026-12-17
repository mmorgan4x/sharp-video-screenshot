"""Realistic low-light test set from the lossless clips.

For each clip: sRGB -> linear, darken by EV stops (dim scene), simulate the
sensor with Poisson-Gaussian noise (shot noise grows with signal, read noise
floor), mild spatial correlation (demosaic / ISP), back to sRGB, H.264 at a
phone-like CRF. Ground truth = the same darkened scene without noise, so dark
detail (the thing a fixed-strength filter destroys) is scored.

  PYTHONPATH=. python tools/make_lowlight.py [--ev 2] [--crf 23]
writes data/llgt/<clip>.mkv (truth, FFV1) and data/ll/<clip>.mp4 (input).
"""
import argparse, os, subprocess
import numpy as np, cv2
import sharpvid as sv

ap = argparse.ArgumentParser()
ap.add_argument("--ev", type=float, default=2.0, help="stops darker than the original")
ap.add_argument("--crf", type=int, default=23)
ap.add_argument("--full-well", type=float, default=900.0, help="electrons at white after darkening (lower = noisier)")
ap.add_argument("--read", type=float, default=2.5, help="read noise, electrons")
ap.add_argument("--tag", default="ll")
a = ap.parse_args()

def to_lin(x): return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
def to_srgb(x): x = np.clip(x, 0, 1); return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)

rng = np.random.default_rng(1)
os.makedirs(f"data/{a.tag}gt", exist_ok=True); os.makedirs(f"data/{a.tag}", exist_ok=True)
for f in sorted(os.listdir("data/gt")):
    clip = f[:-4]
    gt_out, in_out = f"data/{a.tag}gt/{clip}.mkv", f"data/{a.tag}/{clip}.mp4"
    if os.path.exists(in_out):
        continue
    frames, _ = sv.read_frames(f"data/gt/{clip}.mkv", 0, 10 ** 6)
    h, w = frames[0].shape[:2]
    enc = lambda path, args: subprocess.Popen(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{w}x{h}", "-r", "50", "-i", "-", *args, path], stdin=subprocess.PIPE)
    pg = enc(gt_out, ["-c:v", "ffv1", "-pix_fmt", "yuv444p"])
    pn = enc(in_out, ["-c:v", "libx264", "-preset", "medium", "-crf", str(a.crf), "-pix_fmt", "yuv420p"])
    for fr in frames:
        lin = to_lin(fr.astype(np.float64)) * 2.0 ** -a.ev
        e = lin * a.full_well
        noisy = rng.poisson(np.maximum(e, 0)).astype(np.float64) + rng.normal(0, a.read, e.shape)
        n = noisy / a.full_well - lin
        n = cv2.GaussianBlur(n, (0, 0), 0.6) * 1.6   # demosaic/ISP correlation, keep roughly the same power
        pg.stdin.write(sv.to_u8(to_srgb(lin).astype(np.float32)).tobytes())
        pn.stdin.write(sv.to_u8(to_srgb(lin + n).astype(np.float32)).tobytes())
    for p in (pg, pn):
        p.stdin.close(); p.wait()
    print(clip, flush=True)
