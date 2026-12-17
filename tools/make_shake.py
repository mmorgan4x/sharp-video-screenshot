"""Handheld camera-shake blur test set.

Each frame gets its own random motion-blur kernel: a random-walk path (like
hand tremor during the exposure) of random length 0..L px, so some frames are
nearly sharp and others smeared in different directions. Then mild sensor
noise and H.264. Ground truth = the sharp original frame.

  PYTHONPATH=. python tools/make_shake.py [--len 14] [--crf 20] [--tag mb]
writes data/<tag>/<clip>.mp4 (input); truth is data/gt/<clip>.mkv.
"""
import argparse, os, subprocess
import numpy as np, cv2
import sharpvid as sv

ap = argparse.ArgumentParser()
ap.add_argument("--len", type=float, default=14.0, help="max blur path length, px")
ap.add_argument("--crf", type=int, default=20)
ap.add_argument("--noise", type=float, default=2.0, help="noise sigma /255")
ap.add_argument("--tag", default="mb")
a = ap.parse_args()
rng = np.random.default_rng(7)


def shake_kernel(length, size=31):
    """Random-walk blur path with momentum, rasterised and normalised."""
    k = np.zeros((size, size), np.float32)
    if length < 0.5:
        k[size // 2, size // 2] = 1
        return k
    n = 200
    ang = rng.uniform(0, 2 * np.pi)
    v = np.array([np.cos(ang), np.sin(ang)])
    p = np.zeros(2); pts = []
    for _ in range(n):
        v = 0.9 * v + 0.45 * rng.normal(size=2)
        v /= np.linalg.norm(v) + 1e-9
        p = p + v * (length / n)
        pts.append(p.copy())
    pts = np.array(pts); pts -= pts.mean(axis=0)
    for x, y in pts:
        xi, yi = x + size // 2, y + size // 2
        x0, y0 = int(np.floor(xi)), int(np.floor(yi)); fx, fy = xi - x0, yi - y0
        for dx, dy, wt in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
            if 0 <= x0 + dx < size and 0 <= y0 + dy < size:
                k[y0 + dy, x0 + dx] += wt
    return k / k.sum()


os.makedirs(f"data/{a.tag}", exist_ok=True)
log = []
for f in sorted(os.listdir("data/gt")):
    clip = f[:-4]
    out = f"data/{a.tag}/{clip}.mp4"
    if os.path.exists(out):
        continue
    frames, _ = sv.read_frames(f"data/gt/{clip}.mkv", 0, 10 ** 6)
    h, w = frames[0].shape[:2]
    p = subprocess.Popen(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", "30",
                          "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", str(a.crf), "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
    lens = []
    for fr in frames:
        L = a.len * rng.uniform(0, 1) ** 1.5          # skewed: many mild, some strong
        lens.append(L)
        b = cv2.filter2D(fr, -1, shake_kernel(L), borderType=cv2.BORDER_REFLECT)
        b = b + rng.normal(0, a.noise / 255, b.shape).astype(np.float32)
        p.stdin.write(sv.to_u8(b).tobytes())
    p.stdin.close(); p.wait()
    np.save(f"data/{a.tag}/{clip}_blurlen.npy", np.array(lens))
    print(clip, " ".join(f"{x:.0f}" for x in lens[16:25]), flush=True)
