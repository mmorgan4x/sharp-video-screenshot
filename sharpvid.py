"""Sharp video screenshot: multi-frame align + merge, no AI.

Usage:
  python sharpvid.py VIDEO FRAME_INDEX [-r RADIUS] [--scale 1|2] [-o out.png]

Pipeline
  1. decode frames [t-r, t+r]
  2. align each neighbour to the reference frame t with dense optical flow (DIS)
  3. robustness weight per pixel: low where the aligned neighbour disagrees with
     the reference (occlusion, failed flow, scene cut) -> no ghosting
  4. merge
       scale 1: weighted robust average on the reference grid (temporal denoise /
                deblock)
       scale 2: splat every aligned sample onto a 2x grid with a Gaussian kernel
                (simplified kernel-regression super-resolution, Wronski et al. 2019)
  5. light unsharp mask
"""
from __future__ import annotations

import argparse
import sys

import cv2
import numpy as np


# ---------------------------------------------------------------- decoding

def read_frames(path: str, center: int, radius: int) -> tuple[list[np.ndarray], int]:
    """Return frames [center-radius, center+radius] (clipped to the video) as
    float32 BGR in [0,1], plus the index of the reference inside the list."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {path}")
    lo, hi = max(0, center - radius), center + radius
    frames, i = [], 0
    # Sequential decode: seeking in long-GOP H.264 is not frame-exact everywhere.
    while i <= hi:
        ok, f = cap.read()
        if not ok:
            break
        if i >= lo:
            frames.append(f.astype(np.float32) / 255.0)
        i += 1
    cap.release()
    if center - lo >= len(frames):
        raise SystemExit(f"frame {center} out of range")
    return frames, center - lo


def luma(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def to_u8(img: np.ndarray) -> np.ndarray:
    return np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- alignment

_DIS = {}
ROBUST_FLOOR = 0.010  # min noise level for the colour-mismatch test (codec artefacts)
CLEAN_SIGMA = 0.012   # below this noise level: full-res flow with a light (CLEAN_PRE) blur
CLEAN_PRE = 0.7
SHARP_Q = 20.0        # neighbour weight *= (its sharpness / reference sharpness)^SHARP_Q
INTERP = cv2.INTER_LANCZOS4   # sharpest resampling for warping images


def dis(finest=1):
    if finest not in _DIS:
        d = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        # half-resolution flow: far more robust to noise and compression blocks
        # than full-res patches, and still sub-pixel after variational refinement
        d.setFinestScale(finest)
        d.setVariationalRefinementIterations(5)
        d.setVariationalRefinementAlpha(20.0)
        d.setUseSpatialPropagation(True)
        _DIS[finest] = d
    return _DIS[finest]


def flow(a: np.ndarray, b: np.ndarray, finest: int = 1) -> np.ndarray:
    """Dense flow f with a(x) ~ b(x + f(x)); inputs are float luma [0,1]."""
    return dis(finest).calc(to_u8(a), to_u8(b), None)


def warp(img: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Sample img at x + f(x)."""
    h, w = f.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img, gx + f[..., 0], gy + f[..., 1], INTERP,
                     borderMode=cv2.BORDER_REFLECT)


def fb_error(f_ab: np.ndarray, f_ba: np.ndarray) -> np.ndarray:
    """Forward-backward consistency error in pixels."""
    back = warp(f_ba, f_ab)
    return np.linalg.norm(f_ab + back, axis=2)


# ---------------------------------------------------------------- robustness

def noise_sigma(y: np.ndarray, block: int = 16, pct: float = 20) -> float:
    """Noise std of a luma image: Immerkaer's (1996) Laplacian-difference estimator,
    averaged per block, taking a low percentile so texture is not counted as noise."""
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    r = np.abs(cv2.filter2D(y, -1, k))[1:-1, 1:-1]
    h, w = (r.shape[0] // block) * block, (r.shape[1] // block) * block
    m = r[:h, :w].reshape(h // block, block, w // block, block).mean(axis=(1, 3))
    return float(np.sqrt(np.pi / 2) / 6 * np.percentile(m, pct)) + 1e-5


def _noise_from_diff(d, g, mask=None, nb=12):
    """Noise std from a frame difference d (two frames' noise) that also holds
    misalignment error. Misalignment grows with the image gradient g, noise does
    not: model median|d|^2 = a + b*g^2 over gradient bins and take a (the value
    at zero gradient). Robust to fine texture, unlike a plain flat-area median."""
    if mask is not None:
        d, g = d[mask], g[mask]
    else:
        d, g = d.ravel(), g.ravel()
    if d.size < 2000:
        return None
    sub = slice(None, None, max(1, d.size // 400000))
    d, g = np.abs(d[sub]), g[sub]
    qs = np.quantile(g, np.linspace(0, 0.6, nb + 1))
    xs, ys = [], []
    for i in range(nb):
        m = (g >= qs[i]) & (g <= qs[i + 1])
        if m.sum() > 200:
            xs.append(float(np.median(g[m])) ** 2); ys.append((1.4826 * float(np.median(d[m]))) ** 2)
    if len(xs) < 3:
        return None
    A = np.vstack([np.ones(len(xs)), xs]).T
    coef, *_ = np.linalg.lstsq(A, np.array(ys), rcond=None)
    a0 = max(coef[0], 0.0) if coef[1] > 0 else min(ys)
    return float(np.sqrt(max(a0, 0.0) / 2))


def temporal_noise_sigma(frames, ref_i) -> float:
    """Noise that averaging can remove: align the nearest neighbours (half-res,
    blurred flow, robust to noise) and measure how much the reference differs
    from them, separating noise from gradient-driven misalignment. Codec-copied
    noise is the same in every frame and is (rightly) not counted."""
    ry = luma(frames[ref_i])
    nbs = [j for j in (ref_i - 1, ref_i + 1) if 0 <= j < len(frames)]
    if not nbs:
        return noise_sigma(ry)
    b = lambda a: cv2.GaussianBlur(a, (0, 0), 1.0)
    g = np.hypot(cv2.Sobel(ry, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(ry, cv2.CV_32F, 0, 1, ksize=3)) / 8
    g = cv2.GaussianBlur(g, (0, 0), 1.0)
    est = []
    for j in nbs:
        y = luma(frames[j])
        d = ry - warp(y, flow(b(ry), b(y), 1))
        d = d - cv2.GaussianBlur(d, (0, 0), 3)          # drop slow misalignment / lighting
        e = _noise_from_diff(d, g)
        if e is not None:
            est.append(e)
    return float(np.median(est)) + 1e-5 if est else noise_sigma(ry)


def noise_map(stack, ref_i_img, bins=10):
    """Signal-dependent noise: sigma as a function of brightness (camera noise is
    Poisson-Gaussian, and sRGB gamma lifts it in the shadows). Measured from the
    reference minus its aligned nearest neighbours in flat areas, per brightness
    bin. Returns a per-pixel sigma map (luma units) and the (level, sigma) table."""
    ry = luma(ref_i_img)
    yb = cv2.GaussianBlur(ry, (0, 0), 2)
    g = cv2.GaussianBlur(np.hypot(cv2.Sobel(ry, cv2.CV_32F, 1, 0), cv2.Sobel(ry, cv2.CV_32F, 0, 1)), (0, 0), 2)
    flat = g < np.percentile(g, 60)
    near = sorted((s for s in stack if s["aligned"] is not ref_i_img), key=lambda s: s["dist"])[:2]
    ds = []
    for s in near:
        d = ry - luma(s["aligned"])
        ds.append(d - cv2.GaussianBlur(d, (0, 0), 3))
    edges = np.linspace(0, 1, bins + 1)
    lv, sg = [], []
    for b in range(bins):
        m = flat & (yb >= edges[b]) & (yb < edges[b + 1]) & np.all([s["w"] > 0.5 * s["fw"] for s in near], axis=0) if near else None
        if m is None or m.sum() < 400:
            continue
        v = np.concatenate([np.abs(d[m]) for d in ds])
        lv.append(float(np.median(yb[m]))); sg.append(1.4826 * float(np.median(v)) / np.sqrt(2))
    if not lv:
        return None, None
    lv, sg = np.array(lv), np.array(sg)
    if len(sg) >= 3:   # light smoothing of the curve
        sg = np.convolve(np.pad(sg, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
    return np.interp(yb, lv, sg).astype(np.float32) + 1e-5, (lv, sg)


def robustness(ref: np.ndarray, al: np.ndarray, fbe: np.ndarray, sigma: float,
               k: float = 3.0) -> np.ndarray:
    """Per-pixel weight in [0,1] for an aligned neighbour.

    Compares low-passed colour so compression noise does not count as mismatch;
    kills pixels with large forward-backward flow error (occlusions)."""
    d = cv2.GaussianBlur(ref, (0, 0), 1.5) - cv2.GaussianBlur(al, (0, 0), 1.5)
    d2 = np.sum(d * d, axis=2)
    s = k * max(sigma, ROBUST_FLOOR)
    w = np.exp(-d2 / (2 * s * s))
    # forward-backward flow error is NOT used: in flat noisy areas the flow is
    # wrong by many pixels but harmless (the colours still match), and rejecting
    # those pixels throws away most of the denoising. Colour mismatch is the test.
    if fbe is not None:
        w *= np.exp(-(fbe / 4.0) ** 2)
    # erode bad areas a little so the edges of occlusions are also rejected
    w = cv2.erode(w, np.ones((3, 3), np.uint8))
    return w.astype(np.float32)


def sharpness(y: np.ndarray) -> float:
    return float(cv2.Laplacian(y, cv2.CV_32F).var())


# ---------------------------------------------------------------- merging

def align_stack(frames, ref_i, sharp_weight=True, backward=True):
    """Align all frames to frames[ref_i].

    Returns list of dicts with aligned image, weight map, the neighbour->ref flow
    (for splatting) and the neighbour image itself."""
    ref = frames[ref_i]
    ry = luma(ref)
    sig = temporal_noise_sigma(frames, ref_i)
    s_ref = sharpness(cv2.GaussianBlur(ry, (0, 0), 1.0))
    # pre-blur for flow: more when the frame is noisy (noise breaks patch matching)
    # full-res flow with a light blur unless the frames are very noisy (then
    # half-res + stronger blur: noise breaks full-res patch matching)
    clean = sig < CLEAN_SIGMA
    pre = CLEAN_PRE if clean else float(np.clip(0.7 + (sig - 0.004) / 0.01, 0.7, 2.0))
    finest = 0 if clean else 1
    out = []
    for i, f in enumerate(frames):
        if i == ref_i:
            h, w = ry.shape
            out.append(dict(i=i, dist=0, img=f, aligned=f, w=np.ones((h, w), np.float32),
                            f_nr=np.zeros((h, w, 2), np.float32), f_rn=np.zeros((h, w, 2), np.float32), w_nb=np.ones((h, w), np.float32),
                            fw=1.0))
            continue
        y = luma(f)
        fy, fry = (cv2.GaussianBlur(y, (0, 0), pre), cv2.GaussianBlur(ry, (0, 0), pre)) if pre > 0 else (y, ry)
        f_rn = flow(fry, fy, finest)    # ref(x) ~ nb(x + f_rn)
        # nb(x) ~ ref(x + f_nr): only needed to place samples for super-resolution
        f_nr = flow(fy, fry, finest) if backward else -f_rn
        al = warp(f, f_rn)
        w = robustness(ref, al, None, sig)
        # weight for samples in the neighbour's own grid (used by the 2x splat)
        w_nb = warp(w, f_nr)
        w_nb = np.clip(w_nb, 0, 1)
        fw = 1.0
        if sharp_weight:
            s = sharpness(cv2.GaussianBlur(y, (0, 0), 1.0))
            fw = float(np.clip(s / (s_ref + 1e-9), 0.0, 1.0)) ** SHARP_Q
        # temporal distance falloff: far frames are more likely to be wrong
        fw *= 1.0 / (1.0 + 0.05 * abs(i - ref_i))
        out.append(dict(i=i, dist=abs(i - ref_i), img=f, aligned=al, w=w * fw, f_nr=f_nr, f_rn=f_rn, w_nb=w_nb * fw, fw=fw))
    return out, sig


def merge_1x(stack) -> np.ndarray:
    num = np.zeros_like(stack[0]["aligned"])
    den = np.zeros(stack[0]["aligned"].shape[:2], np.float32)
    for s in stack:
        num += s["aligned"] * s["w"][..., None]
        den += s["w"]
    return num / den[..., None]


def _tiles(img, T, S):
    """(ny, nx, T, T, C) view of overlapping tiles; img is padded so tiles cover it."""
    h, w, c = img.shape
    ny, nx = (h - T) // S + 1, (w - T) // S + 1
    st = img.strides
    return np.lib.stride_tricks.as_strided(img, (ny, nx, T, T, c), (S * st[0], S * st[1], st[0], st[1], st[2]))


def merge_wiener(stack, T=16, c=None, noise=None, sigma=None, mask_pow=0.3, sigmap=None):
    """HDR+-style temporal merge (Hasinoff et al. 2016) on aligned frames.

    Per tile and per frequency: where an aligned frame differs from the
    reference by much more than the noise, keep the reference (motion, flow
    error, warp blur); where the difference is noise-sized, average it in.
    Clean input -> output ~ reference; noisy input -> close to a plain mean."""
    ref = next(s["aligned"] for s in stack if s["fw"] == 1.0 and s["w"].min() == 1.0)
    if c is None:
        # noisy frames: average aggressively; clean frames: differences are mostly
        # small misalignments, so keep the reference
        sg = noise_sigma(luma(ref)) if sigma is None else sigma
        c = float(np.clip(4.0 * sg / 0.004, 2.0, 32.0))
    h, w, C = ref.shape
    S = T // 2
    pad = ((S, S + (-h) % S), (S, S + (-w) % S), (0, 0))
    R = np.pad(ref, pad, mode="reflect")
    tR = np.fft.rfft2(_tiles(R, T, S), axes=(2, 3))
    # pixel-domain robustness: where alignment failed, replace with the reference first
    al = []
    for s in stack:
        if s["aligned"] is ref:
            continue
        m = np.clip(s["w"] / max(s["fw"], 1e-6), 0, 1)[..., None] ** mask_pow
        al.append((np.pad(m * s["aligned"] + (1 - m) * ref, pad, mode="reflect"), s["fw"]))
    tA = [(np.fft.rfft2(_tiles(a, T, S), axes=(2, 3)), fw) for a, fw in al]
    # per-tile noise scale from the signal-dependent noise map (1 if none)
    if sigmap is not None:
        st = _tiles(np.pad(sigmap, pad[:2], mode="reflect")[..., None], T, S)[..., 0] ** 2
        scale = st.mean(axis=(2, 3))
        scale = (scale / np.median(scale))[:, :, None, None, None]
    else:
        scale = 1.0
    # noise power spectrum per frequency bin and channel. Compressed noise is
    # coloured (codecs kill high frequencies), so one number per channel is wrong.
    # Robust: median over tiles of |ref - aligned|^2; the median of an exponential
    # is mean*ln2, and a difference holds the noise of two frames.
    if noise is None:
        p = [np.median(np.abs(a - tR) ** 2 / scale, axis=(0, 1)) / np.log(2) / 2 for a, _ in tA]
        noise = np.median(np.stack(p), axis=0) if p else np.zeros(tR.shape[2:])
    noise = np.maximum(noise, 1e-8 * T * T)
    acc = tR.copy()
    wsum = 1.0
    for a, fw in tA:
        d = tR - a
        d2 = np.abs(d) ** 2
        A = d2 / (d2 + c * noise * scale)
        acc += fw * (a + A * d)
        wsum += fw
    out_t = np.fft.irfft2(acc / wsum, s=(T, T), axes=(2, 3))
    # overlap-add with a raised-cosine window (sums to 1 at 50% overlap)
    win1 = 0.5 - 0.5 * np.cos(2 * np.pi * (np.arange(T) + 0.5) / T)
    win = (win1[:, None] * win1[None, :])[None, None, :, :, None]
    out_t = out_t * win
    O = np.zeros_like(R)
    ny, nx = out_t.shape[:2]
    for ty in range(2):
        for tx in range(2):
            blk = out_t[ty::2, tx::2]   # non-overlapping within the subset
            by, bx = blk.shape[:2]
            v = blk.transpose(0, 2, 1, 3, 4).reshape(by * T, bx * T, C)
            y0, x0 = ty * S, tx * S
            O[y0:y0 + v.shape[0], x0:x0 + v.shape[1]] += v
    return O[S:S + h, S:S + w].astype(np.float32)


def merge_fba(stack, T=32, p=11.0, mask_pow=0.3, smooth=1.0):
    """Fourier Burst Accumulation (Delbracio & Sapiro, CVPR 2015) on aligned frames.

    Camera shake blurs each frame in a different direction, so every spatial
    frequency survives in some frame. Per tile and per frequency, weight each
    frame by |F_k|^p / sum_j |F_j|^p: the frame that kept that frequency (was
    sharp in that direction) wins, blurred frames contribute little. p -> 0 is
    a plain average (denoise), p -> inf picks the max. Local tiles handle blur
    that varies across the image. Misaligned pixels fall back to the reference."""
    ref = next(s["aligned"] for s in stack if s["fw"] == 1.0 and s["w"].min() == 1.0)
    h, w, C = ref.shape
    S = T // 2
    pad = ((S, S + (-h) % S), (S, S + (-w) % S), (0, 0))
    imgs = []
    for s in stack:
        if s["aligned"] is ref:
            imgs.append(np.pad(ref, pad, mode="reflect")); continue
        m = np.clip(s["w"] / max(s["fw"], 1e-6), 0, 1)[..., None] ** mask_pow
        imgs.append(np.pad(m * s["aligned"] + (1 - m) * ref, pad, mode="reflect"))
    F = [np.fft.fft2(_tiles(im, T, S), axes=(2, 3)) for im in imgs]           # (ny, nx, T, T, C)
    num = np.zeros_like(F[0]); den = np.zeros(F[0].shape[:4])
    mags = []
    for Fk in F:
        mag = np.abs(Fk).mean(axis=4)                                          # luma-ish magnitude
        if smooth > 0:
            # smooth the magnitude over frequency (paper: Gaussian); FFT layout is
            # circular so wrap-pad before blurring
            ny, nx = mag.shape[:2]
            mm = mag.reshape(ny * nx, T, T)
            mm = np.stack([cv2.GaussianBlur(np.pad(t, 2, mode="wrap").astype(np.float32), (0, 0), smooth)[2:-2, 2:-2] for t in mm])
            mag = mm.reshape(ny, nx, T, T)
        mags.append(mag)
    mmax = np.maximum(np.max(mags, axis=0), 1e-12)                             # normalise: no overflow at high p
    for Fk, mag in zip(F, mags):
        wgt = (mag / mmax) ** p
        num += wgt[..., None] * Fk; den += wgt
    out_t = np.real(np.fft.ifft2(num / den[..., None], axes=(2, 3)))
    win1 = 0.5 - 0.5 * np.cos(2 * np.pi * (np.arange(T) + 0.5) / T)
    out_t = out_t * (win1[:, None] * win1[None, :])[None, None, :, :, None]
    O = np.zeros_like(imgs[0])
    for ty in range(2):
        for tx in range(2):
            blk = out_t[ty::2, tx::2]
            by, bx = blk.shape[:2]
            v = blk.transpose(0, 2, 1, 3, 4).reshape(by * T, bx * T, C)
            O[ty * S:ty * S + v.shape[0], tx * S:tx * S + v.shape[1]] += v
    return O[S:S + h, S:S + w].astype(np.float32)


class _D2Cache(dict):
    def __missing__(self, T):
        fx = np.fft.fftfreq(T)
        d = (2 - 2 * np.cos(2 * np.pi * fx))
        self[T] = (d[None, :] + d[:, None]) / 8 + 0.02     # |grad|^2 response (+ small floor), max ~1
        return self[T]


_D2 = _D2Cache()


def _line_kernel_fft(vx, vy, T):
    """FFT (T x T) of a normalised line blur of vector (vx, vy), centred."""
    k = np.zeros((T, T), np.float32)
    L = max(1, int(np.ceil(np.hypot(vx, vy) * 2)) + 1)
    for t in np.linspace(-0.5, 0.5, L):
        x, y = t * vx, t * vy
        x0, y0 = int(np.floor(x)), int(np.floor(y)); fx, fy = x - x0, y - y0
        for dx, dy, wt in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
            k[(y0 + dy) % T, (x0 + dx) % T] += wt
    return np.fft.fft2(k / k.sum())


def deblur_motion(img, vel, frac=1.0, lam=0.3, T=64, min_len=2.0, max_spread=0.2, max_aniso=None, prior="grad"):
    """Remove motion blur that is the same in every frame (moving subject, pan).

    vel: per-pixel velocity in px/frame (from optical flow). The exposure smears
    each point along frac*vel (frac = shutter time / frame time, unknown: 0.5 is
    a "180-degree" shutter). Per overlapping tile, take the median velocity, build
    the line kernel and apply Wiener deconvolution X = conj(K) Y / (|K|^2 + lam).
    Classical and non-blind given the kernel; it cannot restore frequencies the
    blur zeroed out, and lam trades sharpness against ringing and noise."""
    h, w, C = img.shape
    S = T // 2
    pad = ((S, S + (-h) % S), (S, S + (-w) % S), (0, 0))
    P = np.pad(img, pad, mode="reflect")
    V = np.pad(vel, pad[:2] + ((0, 0),), mode="edge")
    tl = _tiles(P, T, S); tv = _tiles(V, T, S)
    ny, nx = tl.shape[:2]
    win1 = 0.5 - 0.5 * np.cos(2 * np.pi * (np.arange(T) + 0.5) / T)
    win = (win1[:, None] * win1[None, :])[..., None]
    O = np.zeros_like(P)
    for ty in range(ny):
        for tx in range(nx):
            vv = tv[ty, tx].reshape(-1, 2)
            vm = np.median(vv, axis=0)
            spread = np.median(np.linalg.norm(vv - vm, axis=1))
            v = vm * frac
            Y = np.fft.fft2(tl[ty, tx], axes=(0, 1))
            # only where the motion is large and coherent within the tile: small or
            # chaotic motion (faces, water, crowds) gives a wrong kernel -> ringing
            skip = np.hypot(*v) < min_len or spread > max_spread * np.hypot(*vm) + 0.5
            if not skip and max_aniso is not None:
                # is the tile actually blurred along the motion? blur suppresses
                # gradients along v relative to across v (sharp moving content,
                # e.g. a fast shutter, has no such deficit and is left alone)
                yt = tl[ty, tx].mean(axis=2)
                gx = np.diff(yt, axis=1)[:-1]; gy = np.diff(yt, axis=0)[:, :-1]
                u = vm / (np.hypot(*vm) + 1e-9)
                along = np.mean((gx * u[0] + gy * u[1]) ** 2); across = np.mean((-gx * u[1] + gy * u[0]) ** 2)
                skip = along / (across + 1e-12) > max_aniso
            if skip:
                X = Y
            else:
                K = _line_kernel_fft(v[0], v[1], T)[..., None]
                if prior == "grad":
                    # gradient (Laplacian-type) prior: regularise high frequencies,
                    # where the blur's nulls are, instead of all frequencies alike
                    X = np.conj(K) * Y / (np.abs(K) ** 2 + lam * _D2[T][..., None])
                else:
                    X = np.conj(K) * Y / (np.abs(K) ** 2 + lam)
            O[ty * S:ty * S + T, tx * S:tx * S + T] += np.real(np.fft.ifft2(X, axes=(0, 1))) * win
    return np.clip(O[S:S + h, S:S + w], 0, 1).astype(np.float32)


def velocity(frames, ref_i):
    """Per-pixel velocity (px/frame) at the reference: half the flow between the
    previous and next frames (central difference), full-res DIS."""
    ry = luma(frames[ref_i])
    b = lambda a: cv2.GaussianBlur(a, (0, 0), 0.7)
    vs = []
    if ref_i + 1 < len(frames):
        vs.append(flow(b(ry), b(luma(frames[ref_i + 1])), 0))
    if ref_i - 1 >= 0:
        vs.append(-flow(b(ry), b(luma(frames[ref_i - 1])), 0))
    return np.mean(vs, axis=0)


def sharpest_index(frames, center, radius=2):
    """Index of the sharpest frame within center +- radius (Laplacian energy on
    a lightly blurred luma, so noise does not count as sharpness)."""
    best, bi = -1.0, center
    for i in range(max(0, center - radius), min(len(frames), center + radius + 1)):
        v = sharpness(cv2.GaussianBlur(luma(frames[i]), (0, 0), 1.0))
        if v > best:
            best, bi = v, i
    return bi


def merge_2x(stack, ref_img, scale=2, sigma_k=0.55) -> np.ndarray:
    """Kernel splatting onto a scale-x grid.

    Every pixel of every frame is a sample of the scene at a sub-pixel position
    (x + f_nr(x)) in reference coordinates. Each sample is spread onto the
    nearby high-res pixels with a Gaussian of sigma_k (in high-res pixels)."""
    h, w = ref_img.shape[:2]
    H, W = h * scale, w * scale
    num = np.zeros((H * W, 3), np.float64)
    den = np.zeros(H * W, np.float64)
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    # pixel centres: low-res pixel x covers [x-0.5, x+0.5] -> hi-res centre (x+0.5)*s-0.5
    for s in stack:
        px = (gx + s["f_nr"][..., 0] + 0.5) * scale - 0.5
        py = (gy + s["f_nr"][..., 1] + 0.5) * scale - 0.5
        ws = s["w_nb"]
        ok = (ws > 0.02) & (px > -0.5) & (py > -0.5) & (px < W - 0.5) & (py < H - 0.5)
        px, py, ws = px[ok], py[ok], ws[ok]
        col = s["img"][ok].astype(np.float64)
        bx, by = np.floor(px).astype(np.int64), np.floor(py).astype(np.int64)
        for dy in (-1, 0, 1, 2):
            for dx in (-1, 0, 1, 2):
                tx, ty = bx + dx, by + dy
                inb = (tx >= 0) & (ty >= 0) & (tx < W) & (ty < H)
                d2 = (tx - px) ** 2 + (ty - py) ** 2
                k = np.exp(-d2 / (2 * sigma_k ** 2)) * ws
                k = np.where(inb, k, 0.0)
                idx = np.where(inb, ty * W + tx, 0)
                den += np.bincount(idx, weights=k, minlength=H * W)
                for c in range(3):
                    num[:, c] += np.bincount(idx, weights=k * col[:, c], minlength=H * W)
    den = den.reshape(H, W)
    num = num.reshape(H, W, 3)
    up = cv2.resize(ref_img, (W, H), interpolation=cv2.INTER_CUBIC)
    # blend with bicubic where support is thin
    conf = np.clip(den / 0.5, 0, 1)[..., None]
    out = np.where(den[..., None] > 1e-6, num / np.maximum(den, 1e-6)[..., None], up)
    return (conf * out + (1 - conf) * up).astype(np.float32)


def _down(img, scale):
    h, w = img.shape[:2]
    return cv2.resize(img, (w // scale, h // scale), interpolation=cv2.INTER_AREA)


def _up(img, size, interp=cv2.INTER_CUBIC):
    return cv2.resize(img, size, interpolation=interp)


def merge_sr(stack, ref_img, scale=2, iters=10, lam=1.0, sigma=None, base=None, robust_k=3.0):
    """Multi-frame super-resolution by iterative back-projection (Irani & Peleg 1991).

    Start from a denoised (Wiener-merged) reference upscaled with Lanczos. Then
    repeat: simulate every low-res frame from the high-res estimate (warp with
    its flow, downsample), take the residual against what that frame really
    shows, and push the residual back onto the high-res grid. Sub-pixel motion
    between frames is what lets this recover detail a single frame lacks.
    Residuals much larger than the noise (bad alignment) are ignored."""
    h, w = ref_img.shape[:2]
    H, W = h * scale, w * scale
    if base is None:
        base = merge_wiener(stack, sigma=sigma)
    X = _up(base, (W, H), cv2.INTER_LANCZOS4)
    sg = max(noise_sigma(luma(ref_img)) if sigma is None else sigma, ROBUST_FLOOR)
    # high-res flows, both directions, and weights on the high-res grid
    hr = []
    for s in stack:
        F_nr = _up(s["f_nr"], (W, H), cv2.INTER_LINEAR) * scale
        F_rn = _up(s["f_rn"], (W, H), cv2.INTER_LINEAR) * scale
        wn = np.clip(s["w_nb"], 0, 1)
        hr.append((s, F_nr, F_rn, wn))
    for it in range(iters):
        num = np.zeros_like(X)
        den = np.zeros((H, W), np.float32)
        for s, F_nr, F_rn, wn in hr:
            sim = _down(warp(X, F_nr), scale)                # what frame k should look like
            r = s["img"] - sim                                 # low-res residual in frame k's grid
            rw = wn * np.exp(-np.sum(r * r, axis=2) / (2 * (robust_k * sg) ** 2))
            R = _up(r * rw[..., None], (W, H))                 # back to high res (frame k coords)
            Wt = _up(rw, (W, H))
            num += warp(R, F_rn)                               # into reference coords
            den += warp(Wt, F_rn)
        X = X + lam * num / np.maximum(den, 1e-3)[..., None] * np.clip(den, 0, 1)[..., None]
    return np.clip(X, 0, 1).astype(np.float32)


def unsharp(img: np.ndarray, amount: float, radius: float = 1.0) -> np.ndarray:
    if amount <= 0:
        return img
    blur = cv2.GaussianBlur(img, (0, 0), radius)
    return np.clip(img + amount * (img - blur), 0, 1)


BIL_K = 8.0   # adaptive bilateral: colour sigma = max(floor, BIL_K * local input noise)


def adaptive_bilateral(img, sigmap, k=None, lo=8.0, hi=40.0):
    """Bilateral whose colour sigma follows the local noise level: strong in
    noisy shadows, gentle where the noise is low (keeps faint detail). Runs
    cv2.bilateralFilter at a few fixed strengths and blends per pixel."""
    k = BIL_K if k is None else k
    sc = np.clip(k * sigmap * 255, lo, hi)
    levels = np.geomspace(lo, hi, 6)
    outs = [cv2.bilateralFilter(img.astype(np.float32), 9, L / 255.0, 3) for L in levels]
    li = np.clip(np.log(sc / lo) / np.log(hi / lo) * (len(levels) - 1), 0, len(levels) - 1 - 1e-6)
    i0 = np.floor(li).astype(int); t = (li - i0)[..., None]
    stk = np.stack(outs)
    yy, xx = np.indices(sc.shape)
    return (1 - t) * stk[i0, yy, xx] + t * stk[i0 + 1, yy, xx]


def spatial_denoise(img, strength, method="bilateral"):
    """Final light spatial pass: removes the low-frequency blotches left by
    codec-copied noise, which no temporal merge can see.
    bilateral: strength = colour sigma in 1/255 (default 20), 9 px window, sigma_s 3.
    nlm: strength = NL-means h (Buades et al. 2005)."""
    if strength <= 0:
        return img
    if method == "nlm":
        return cv2.fastNlMeansDenoisingColored(to_u8(img), None, strength, strength, 7, 21).astype(np.float32) / 255.0
    return cv2.bilateralFilter(img.astype(np.float32), 9, strength / 255.0, 3)


def enhance(frames, ref_i, scale=1, sharpen=None, sigma_k=0.55, method="mean", denoise=20.0, denoise_method="adaptive"):
    stack, sig = align_stack(frames, ref_i, backward=scale > 1)
    sigmap = noise_map(stack, frames[ref_i])[0] if denoise_method == "adaptive" else None
    if scale == 1:
        # robust weighted mean: on real footage (tools/real_score.py) it beat the
        # Wiener merge by ~1 dB; Wiener stays available for comparison
        out = merge_wiener(stack, sigma=sig, sigmap=sigmap) if method == "wiener" else merge_1x(stack)
        if denoise_method == "adaptive" and sigmap is not None:
            out = adaptive_bilateral(out, sigmap) if denoise > 0 else out
        else:
            out = spatial_denoise(out, denoise, "bilateral" if denoise_method == "adaptive" else denoise_method)
        sharpen = 0.0 if sharpen is None else sharpen
    else:
        m1 = merge_wiener(stack, sigma=sig, sigmap=sigmap) if method == "wiener" else merge_1x(stack)
        base = adaptive_bilateral(m1, sigmap) if (denoise_method == "adaptive" and sigmap is not None and denoise > 0) else spatial_denoise(m1, denoise, "bilateral" if denoise_method == "adaptive" else denoise_method)
        out = merge_2x(stack, frames[ref_i], scale, sigma_k) if method == "splat" else merge_sr(stack, frames[ref_i], scale, sigma=sig, base=base)
        sharpen = 0.0 if sharpen is None else sharpen
    return unsharp(out, sharpen, 1.0 * scale), stack


# ---------------------------------------------------------------- cli

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("frame", nargs="?", type=int, help="frame index (or use --at)")
    ap.add_argument("--at", type=float, help="time in seconds instead of a frame index")
    ap.add_argument("--compare", help="also save a side-by-side paused | enhanced image here")
    ap.add_argument("-r", "--radius", type=int, default=6, help="frames each side (real footage: r2 +2.5, r4 +2.9, r6 +3.3 dB)")
    ap.add_argument("--scale", type=int, default=1, choices=(1, 2))
    ap.add_argument("--sharpen", type=float, default=None)
    ap.add_argument("--denoise", type=float, default=20.0, help="final bilateral colour sigma in 1/255 (0 = off)")
    ap.add_argument("-o", "--out", default="sharp.png")
    ap.add_argument("--raw", help="also save the plain paused frame here")
    ap.add_argument("--deblur", type=float, nargs="?", const=1.0, default=0.0, metavar="FRAC",
                    help="reduce motion blur from movement (pan, moving subject) by deconvolving along the measured motion; "
                         "FRAC = shutter time / frame time (default 1.0 when given; night video is usually ~1). Off by default: "
                         "on sharp footage it only adds ringing")
    ap.add_argument("--no-lucky", action="store_true", help="keep the paused frame as reference instead of the sharpest frame within +-2")
    a = ap.parse_args(argv)
    if a.frame is None:
        if a.at is None:
            ap.error("give FRAME or --at SECONDS")
        cap = cv2.VideoCapture(a.video); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0; cap.release()
        a.frame = int(round(a.at * fps))
    frames, ri = read_frames(a.video, a.frame, a.radius)
    paused_i = ri
    if not a.no_lucky:
        ri = sharpest_index(frames, ri, 2)
        if ri != paused_i:
            print(f"using the sharpest nearby frame: {ri - paused_i:+d}")
    out, stack = enhance(frames, ri, a.scale, a.sharpen, denoise=a.denoise)
    if a.deblur > 0 and a.scale == 1:
        near = {s["i"] - ri: s["f_rn"] for s in stack if abs(s["i"] - ri) == 1}
        vel = np.mean([near[d] * d for d in near], axis=0) if near else velocity(frames, ri)
        out = deblur_motion(out, vel, a.deblur)
    cv2.imwrite(a.out, to_u8(out))
    if a.raw:
        cv2.imwrite(a.raw, to_u8(frames[paused_i]))
    if a.compare:
        raw = frames[paused_i]
        if raw.shape != out.shape:
            raw = cv2.resize(raw, (out.shape[1], out.shape[0]), interpolation=cv2.INTER_LANCZOS4)
        cv2.imwrite(a.compare, to_u8(np.hstack([raw, out])))
    print(f"wrote {a.out} ({len(frames)} frames merged)")


if __name__ == "__main__":
    sys.exit(main())
