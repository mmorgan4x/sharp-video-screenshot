// sharp.js: multi-frame "sharp screenshot" core in plain JS (no deps).
// Same pipeline as sharpvid.py:
//   align (pyramidal dense Lucas-Kanade, half res) -> colour robustness ->
//   HDR+-style Wiener merge on 16x16 FFT tiles -> light bilateral finish.
// Images are planar Float32Array channels in [0,1]: {w, h, c: [R, G, B]}.
// Runs in a browser worker and in Node (tools/node_eval.mjs).

// ------------------------------------------------------------ basics

export function luma(img) {
  const { w, h, c } = img, n = w * h, y = new Float32Array(n);
  for (let i = 0; i < n; i++) y[i] = 0.299 * c[0][i] + 0.587 * c[1][i] + 0.114 * c[2][i];
  return y;
}

function gaussKernel(sigma) {
  const r = Math.max(1, Math.ceil(3 * sigma)), k = new Float32Array(2 * r + 1);
  let s = 0;
  for (let i = -r; i <= r; i++) { k[i + r] = Math.exp(-(i * i) / (2 * sigma * sigma)); s += k[i + r]; }
  for (let i = 0; i < k.length; i++) k[i] /= s;
  return k;
}

export function blur(src, w, h, sigma) {
  if (sigma <= 0) return src.slice();
  const k = gaussKernel(sigma), r = (k.length - 1) >> 1;
  const tmp = new Float32Array(w * h), out = new Float32Array(w * h);
  const refl = (v, n) => { v = v < 0 ? -v : v >= n ? 2 * n - 2 - v : v; return v < 0 ? 0 : v >= n ? n - 1 : v; };
  for (let y = 0; y < h; y++) {
    const o = y * w;
    for (let x = 0; x < w; x++) {
      let s = 0;
      if (x >= r && x < w - r) { const b = o + x - r; for (let j = 0; j < k.length; j++) s += k[j] * src[b + j]; }
      else for (let j = -r; j <= r; j++) s += k[j + r] * src[o + refl(x + j, w)];
      tmp[o + x] = s;
    }
  }
  for (let y = 0; y < h; y++) {
    const o = y * w;
    if (y >= r && y < h - r) {
      for (let x = 0; x < w; x++) out[o + x] = 0;
      for (let j = 0; j < k.length; j++) { const kj = k[j], b = (y - r + j) * w; for (let x = 0; x < w; x++) out[o + x] += kj * tmp[b + x]; }
    } else {
      for (let x = 0; x < w; x++) { let s = 0; for (let j = -r; j <= r; j++) s += k[j + r] * tmp[refl(y + j, h) * w + x]; out[o + x] = s; }
    }
  }
  return out;
}

// box sum over (2r+1)^2 window, edges clamped (separable running sums)
function boxSum(src, w, h, r) {
  const tmp = new Float32Array(w * h), out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const o = y * w;
    let s = 0;
    for (let j = -r; j <= r; j++) s += src[o + Math.min(w - 1, Math.max(0, j))];
    for (let x = 0; x < w; x++) {
      tmp[o + x] = s;
      s += src[o + Math.min(w - 1, x + r + 1)] - src[o + Math.max(0, x - r)];
    }
  }
  for (let x = 0; x < w; x++) {
    let s = 0;
    for (let j = -r; j <= r; j++) s += tmp[Math.min(h - 1, Math.max(0, j)) * w + x];
    for (let y = 0; y < h; y++) {
      out[y * w + x] = s;
      s += tmp[Math.min(h - 1, y + r + 1) * w + x] - tmp[Math.max(0, y - r) * w + x];
    }
  }
  return out;
}

function down2(src, w, h) {
  const W = w >> 1, H = h >> 1, out = new Float32Array(W * H);
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) {
      const i = 2 * y * w + 2 * x;
      out[y * W + x] = 0.25 * (src[i] + src[i + 1] + src[i + w] + src[i + w + 1]);
    }
  return out;
}

// bilinear sample with clamped coordinates
function bil(src, w, h, x, y) {
  x = x < 0 ? 0 : x > w - 1 ? w - 1 : x;
  y = y < 0 ? 0 : y > h - 1 ? h - 1 : y;
  const x0 = Math.min(w - 2, x | 0), y0 = Math.min(h - 2, y | 0), fx = x - x0, fy = y - y0, i = y0 * w + x0;
  return (src[i] * (1 - fx) + src[i + 1] * fx) * (1 - fy) + (src[i + w] * (1 - fx) + src[i + w + 1] * fx) * fy;
}

// Catmull-Rom bicubic sample (sharper than bilinear; matters for clean frames).
// No allocations: weights are computed inline.
function bic(src, w, h, x, y) {
  x = x < 0 ? 0 : x > w - 1 ? w - 1 : x;
  y = y < 0 ? 0 : y > h - 1 ? h - 1 : y;
  const xi = Math.floor(x), yi = Math.floor(y), tx = x - xi, ty = y - yi;
  const tx2 = tx * tx, tx3 = tx2 * tx, ty2 = ty * ty, ty3 = ty2 * ty;
  const wx0 = (-tx3 + 2 * tx2 - tx) / 2, wx1 = (3 * tx3 - 5 * tx2 + 2) / 2, wx2 = (-3 * tx3 + 4 * tx2 + tx) / 2, wx3 = (tx3 - tx2) / 2;
  const wy0 = (-ty3 + 2 * ty2 - ty) / 2, wy1 = (3 * ty3 - 5 * ty2 + 2) / 2, wy2 = (-3 * ty3 + 4 * ty2 + ty) / 2, wy3 = (ty3 - ty2) / 2;
  if (xi >= 1 && xi < w - 2 && yi >= 1 && yi < h - 2) {
    let o = (yi - 1) * w + xi - 1, s = 0;
    s += wy0 * (wx0 * src[o] + wx1 * src[o + 1] + wx2 * src[o + 2] + wx3 * src[o + 3]); o += w;
    s += wy1 * (wx0 * src[o] + wx1 * src[o + 1] + wx2 * src[o + 2] + wx3 * src[o + 3]); o += w;
    s += wy2 * (wx0 * src[o] + wx1 * src[o + 1] + wx2 * src[o + 2] + wx3 * src[o + 3]); o += w;
    s += wy3 * (wx0 * src[o] + wx1 * src[o + 1] + wx2 * src[o + 2] + wx3 * src[o + 3]);
    return s;
  }
  const WX = [wx0, wx1, wx2, wx3], WY = [wy0, wy1, wy2, wy3];
  let s = 0;
  for (let j = 0; j < 4; j++) {
    const yy = Math.min(h - 1, Math.max(0, yi - 1 + j)) * w;
    let r = 0;
    for (let i = 0; i < 4; i++) r += WX[i] * src[yy + Math.min(w - 1, Math.max(0, xi - 1 + i))];
    s += WY[j] * r;
  }
  return s;
}

export function warp(src, w, h, fx, fy, cubic = false) {
  const out = new Float32Array(w * h), S = cubic ? bic : bil;
  for (let y = 0, i = 0; y < h; y++) for (let x = 0; x < w; x++, i++) out[i] = S(src, w, h, x + fx[i], y + fy[i]);
  return out;
}

// ------------------------------------------------------------ optical flow

// LK iterations at one pyramid level, refining (ux, uy) in place
function lkLevel(a, b, ww, hh, ux, uy, iters, win, reg, cubic = false, smooth = true) {
  const n = ww * hh;
    // gradients of I0 (inverse-compositional style: structure tensor fixed per level)
    const gx = new Float32Array(n), gy = new Float32Array(n);
    for (let y = 0, i = 0; y < hh; y++) for (let x = 0; x < ww; x++, i++) {
      gx[i] = 0.5 * (a[y * ww + Math.min(ww - 1, x + 1)] - a[y * ww + Math.max(0, x - 1)]);
      gy[i] = 0.5 * (a[Math.min(hh - 1, y + 1) * ww + x] - a[Math.max(0, y - 1) * ww + x]);
    }
    const xx = new Float32Array(n), xy = new Float32Array(n), yy = new Float32Array(n);
    for (let i = 0; i < n; i++) { xx[i] = gx[i] * gx[i]; xy[i] = gx[i] * gy[i]; yy[i] = gy[i] * gy[i]; }
    const A11 = boxSum(xx, ww, hh, win), A12 = boxSum(xy, ww, hh, win), A22 = boxSum(yy, ww, hh, win);
    const area = (2 * win + 1) ** 2, eps = reg * area;
    const bx = new Float32Array(n), by = new Float32Array(n);
    for (let it = 0; it < iters; it++) {
      const bw = warp(b, ww, hh, ux, uy, cubic);
      for (let i = 0; i < n; i++) { const t = bw[i] - a[i]; bx[i] = gx[i] * t; by[i] = gy[i] * t; }
      const B1 = boxSum(bx, ww, hh, win), B2 = boxSum(by, ww, hh, win);
      for (let i = 0; i < n; i++) {
        const a11 = A11[i] + eps, a22 = A22[i] + eps, a12 = A12[i], det = a11 * a22 - a12 * a12;
        let du = -(a22 * B1[i] - a12 * B2[i]) / det, dv = -(-a12 * B1[i] + a11 * B2[i]) / det;
        // limit step so bad solves cannot explode
        const m = Math.hypot(du, dv); if (m > 1) { du /= m; dv /= m; }
        ux[i] += du; uy[i] += dv;
      }
      // light smoothing keeps the field coherent (like DIS densification)
      if (smooth) {
        const sx = boxSum(ux, ww, hh, 1), sy = boxSum(uy, ww, hh, 1);
        for (let i = 0; i < n; i++) { ux[i] = sx[i] / 9; uy[i] = sy[i] / 9; }
      }
    }
}

// Dense pyramidal Lucas-Kanade: returns (fx, fy) with I0(x) ~ I1(x + f(x)).
// Window = (2*win+1)^2 Gaussian-ish (box of blurred gradients). Flat areas get
// no update (regularised 2x2 solve), so coarse-level motion propagates into them.
export function lkFlow(I0, I1, w, h, { minSize = 24, iters = 5, win = 4, reg = 1e-4 } = {}) {
  const pyr = [[I0, I1, w, h]];
  while (true) {
    const [a, b, ww, hh] = pyr[pyr.length - 1];
    if (Math.min(ww, hh) / 2 < minSize) break;
    pyr.push([down2(blur(a, ww, hh, 0.8), ww, hh), down2(blur(b, ww, hh, 0.8), ww, hh), ww >> 1, hh >> 1]);
  }
  let fx = null, fy = null, pw = 0, ph = 0;
  for (let L = pyr.length - 1; L >= 0; L--) {
    const [a, b, ww, hh] = pyr[L], n = ww * hh;
    // initialise from the coarser level
    const ux = new Float32Array(n), uy = new Float32Array(n);
    if (fx) for (let y = 0, i = 0; y < hh; y++) for (let x = 0; x < ww; x++, i++) {
      const sx = Math.min(pw - 1, (x + 0.5) / 2 - 0.5), sy = Math.min(ph - 1, (y + 0.5) / 2 - 0.5);
      ux[i] = 2 * bil(fx, pw, ph, sx, sy); uy[i] = 2 * bil(fy, pw, ph, sx, sy);
    }
    lkLevel(a, b, ww, hh, ux, uy, iters, win, reg);
    fx = ux; fy = uy; pw = ww; ph = hh;
  }
  return [fx, fy];
}

// flow at half resolution (robust to noise and codec blocks), upsampled to full
export const FLOW_OPTS = { refine: 3, refineWin: 3, refinePre: 0.7 };   // full-res sub-pixel refinement after the half-res pyramid
export function flowHalf(I0, I1, w, h, pre = 1.0) {
  const a = down2(blur(I0, w, h, pre), w, h), b = down2(blur(I1, w, h, pre), w, h), W = w >> 1, H = h >> 1;
  const [fx, fy] = lkFlow(a, b, W, H, FLOW_OPTS);
  const ox = new Float32Array(w * h), oy = new Float32Array(w * h);
  for (let y = 0, i = 0; y < h; y++) for (let x = 0; x < w; x++, i++) {
    const sx = Math.min(W - 1, (x + 0.5) / 2 - 0.5), sy = Math.min(H - 1, (y + 0.5) / 2 - 0.5);
    ox[i] = 2 * bil(fx, W, H, sx, sy); oy[i] = 2 * bil(fy, W, H, sx, sy);
  }
  // optional sub-pixel refinement at full resolution (like DIS's finest-level pass)
  const R = FLOW_OPTS.refine ?? 0;
  if (R > 0) lkLevel(blur(I0, w, h, FLOW_OPTS.refinePre ?? pre), blur(I1, w, h, FLOW_OPTS.refinePre ?? pre), w, h, ox, oy, R, FLOW_OPTS.refineWin ?? 3, FLOW_OPTS.refineReg ?? 1e-4, FLOW_OPTS.refineCubic ?? false, FLOW_OPTS.refineSmooth ?? true);
  return [ox, oy];
}

// ------------------------------------------------------------ noise + robustness

// median by quickselect (O(n)); copies into a Float64Array
function median(arr) {
  const n = arr.length;
  if (!n) return 0;
  const a = Float64Array.from(arr), k = n >> 1;
  let lo = 0, hi = n - 1;
  while (lo < hi) {
    const piv = a[(lo + hi) >> 1];
    let i = lo, j = hi;
    while (i <= j) {
      while (a[i] < piv) i++;
      while (a[j] > piv) j--;
      if (i <= j) { const t = a[i]; a[i] = a[j]; a[j] = t; i++; j--; }
    }
    if (k <= j) hi = j; else if (k >= i) lo = i; else break;
  }
  return a[k];
}

// noise averaging can remove: reference vs aligned nearest neighbours, flat areas
// gradient magnitude (Sobel/8, lightly blurred), used to tell noise from misalignment
function gradMag(Y, w, h) {
  const g = new Float32Array(w * h);
  for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
    const i = y * w + x;
    const gx = (Y[i - w + 1] + 2 * Y[i + 1] + Y[i + w + 1] - Y[i - w - 1] - 2 * Y[i - 1] - Y[i + w - 1]) / 8;
    const gy = (Y[i + w - 1] + 2 * Y[i + w] + Y[i + w + 1] - Y[i - w - 1] - 2 * Y[i - w] - Y[i - w + 1]) / 8;
    g[i] = Math.hypot(gx, gy);
  }
  return blur(g, w, h, 1.0);
}

// noise std from a frame difference that also holds misalignment error: fit
// median|d|^2 = a + b*g^2 over gradient bins and take a (zero-gradient value)
function noiseFromDiff(d, g, step = 3, nb = 12) {
  const n = Math.floor(d.length / step), dd = new Float32Array(n), gg = new Float32Array(n);
  for (let i = 0, k = 0; k < n; i += step, k++) { dd[k] = Math.abs(d[i]); gg[k] = g[i]; }
  const order = Array.from(gg.keys()).sort((a, b) => gg[a] - gg[b]).slice(0, Math.floor(0.6 * n));
  const per = Math.floor(order.length / nb), xs = [], ys = [];
  for (let b = 0; b < nb; b++) {
    const idx = order.slice(b * per, (b + 1) * per);
    if (idx.length < 200) continue;
    const gm = median(idx.map((i) => gg[i])), dm = 1.4826 * median(idx.map((i) => dd[i]));
    xs.push(gm * gm); ys.push(dm * dm);
  }
  if (xs.length < 3) return null;
  const mx = xs.reduce((a, b) => a + b) / xs.length, my = ys.reduce((a, b) => a + b) / ys.length;
  let sxy = 0, sxx = 0; xs.forEach((x, i) => { sxy += (x - mx) * (ys[i] - my); sxx += (x - mx) ** 2; });
  const slope = sxx > 0 ? sxy / sxx : 0, a0 = slope > 0 ? Math.max(0, my - slope * mx) : Math.min(...ys);
  return Math.sqrt(a0 / 2);
}

// noise averaging can remove: reference vs aligned nearest neighbours, with
// gradient-driven misalignment separated out (as sharpvid.temporal_noise_sigma)
export function temporalNoise(Y0, Ys, w, h) {
  const g = gradMag(Y0, w, h), est = [];
  for (const Y of Ys) {
    const [fx, fy] = flowHalf(Y0, Y, w, h, 1.0);
    const wy = warp(Y, w, h, fx, fy);
    const d = new Float32Array(w * h);
    for (let i = 0; i < d.length; i++) d[i] = Y0[i] - wy[i];
    const db = blur(d, w, h, 3);
    for (let i = 0; i < d.length; i++) d[i] -= db[i];
    const e = noiseFromDiff(d, g);
    if (e !== null) est.push(e);
  }
  return est.length ? median(est) + 1e-5 : 0.004;
}

// signal-dependent noise map (as sharpvid.noise_map): sigma per brightness bin,
// from the reference minus its aligned nearest neighbours in flat, well-aligned areas
export function noiseMap(Yref, nbs, w, h, bins = 10) {
  // nbs: [{Y: aligned luma, w: weights 0..1}] (nearest two)
  const yb = blur(Yref, w, h, 2), g = gradMag(Yref, w, h);
  const thr = median(g.filter((_, i) => i % 5 === 0).map((x) => x)) * 1.0;   // ~50th pct
  const ds = nbs.map((n) => { const d = new Float32Array(w * h); for (let i = 0; i < d.length; i++) d[i] = Yref[i] - n.Y[i]; const b = blur(d, w, h, 3); for (let i = 0; i < d.length; i++) d[i] -= b[i]; return d; });
  const lv = [], sg = [];
  for (let b = 0; b < bins; b++) {
    const lo = b / bins, hi = (b + 1) / bins, vals = [], ys = [];
    for (let i = 0; i < yb.length; i += 2) {
      if (yb[i] < lo || yb[i] >= hi || g[i] >= thr) continue;
      if (nbs.some((n) => n.w[i] < 0.5)) continue;
      ys.push(yb[i]); ds.forEach((d) => vals.push(Math.abs(d[i])));
    }
    if (ys.length < 200) continue;
    lv.push(median(ys)); sg.push(1.4826 * median(vals) / Math.SQRT2);
  }
  const map = new Float32Array(w * h);
  if (!lv.length) { map.fill(0.002); return map; }
  const sm = sg.map((v, i) => sg.length >= 3 ? 0.25 * sg[Math.max(0, i - 1)] + 0.5 * v + 0.25 * sg[Math.min(sg.length - 1, i + 1)] : v);
  for (let i = 0; i < map.length; i++) {
    const v = yb[i];
    let k = 0; while (k < lv.length - 1 && lv[k + 1] < v) k++;
    const s = v <= lv[0] ? sm[0] : v >= lv[lv.length - 1] ? sm[sm.length - 1] : sm[k] + (sm[k + 1] - sm[k]) * (v - lv[k]) / (lv[k + 1] - lv[k]);
    map[i] = s + 1e-5;
  }
  return map;
}

export const ROBUST = { k: 3, floor: 0.008 };   // stricter than Python (k4, 0.012): LK flow is weaker than DIS
const CLEAN_SIGMA = 0;   // full-res flow when sigma below this: off (+0.03 dB for 40% more time)

function robustness(ref, al, w, h, sigma, fw, k = ROBUST.k) {
  // compared at half resolution: the test is on low-passed colour anyway (4x cheaper)
  const s = k * Math.max(sigma, ROBUST.floor), W = w >> 1, H = h >> 1, d2h = new Float32Array(W * H);
  for (let ch = 0; ch < 3; ch++) {
    const a = blur(down2(ref.c[ch], w, h), W, H, 0.75), b = blur(down2(al.c[ch], w, h), W, H, 0.75);
    for (let i = 0; i < d2h.length; i++) { const d = a[i] - b[i]; d2h[i] += d * d; }
  }
  const wt = new Float32Array(w * h);
  for (let y = 0, i = 0; y < h; y++) for (let x = 0; x < w; x++, i++) {
    const d2 = bil(d2h, W, H, Math.min(W - 1, (x + 0.5) / 2 - 0.5), Math.min(H - 1, (y + 0.5) / 2 - 0.5));
    wt[i] = Math.exp(-d2 / (2 * s * s));
  }
  // 3x3 erosion (min filter), separable
  const tmp = new Float32Array(w * h), out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const o = y * w;
    for (let x = 0; x < w; x++) {
      const a = wt[o + Math.max(0, x - 1)], b = wt[o + x], c = wt[o + Math.min(w - 1, x + 1)];
      tmp[o + x] = a < b ? (a < c ? a : c) : (b < c ? b : c);
    }
  }
  for (let y = 0; y < h; y++) {
    const u = Math.max(0, y - 1) * w, m = y * w, d = Math.min(h - 1, y + 1) * w;
    for (let x = 0; x < w; x++) {
      const a = tmp[u + x], b = tmp[m + x], c = tmp[d + x];
      out[m + x] = a < b ? (a < c ? a : c) : (b < c ? b : c);
    }
  }
  return out;
}

function sharpness(Y, w, h) {
  const b = blur(Y, w, h, 1.0);
  let s = 0, s2 = 0, n = 0;
  for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
    const i = y * w + x, l = b[i - 1] + b[i + 1] + b[i - w] + b[i + w] - 4 * b[i];
    s += l; s2 += l * l; n++;
  }
  return s2 / n - (s / n) ** 2;
}

// align one neighbour to the reference; returns {aligned, w (pixel weight), fw}
export function alignOne(ref, Yref, nb, sigma, dist, sRef) {
  const { w, h } = ref, Y = luma(nb);
  // like sharpvid.py: clean-ish frames get full-res flow without pre-blur
  // (sub-pixel accuracy on texture); noisy ones half-res + blur (robustness)
  const clean = sigma < CLEAN_SIGMA;
  const pre = FLOW_OPTS.pre ?? Math.min(2.0, Math.max(0.7, 0.7 + (sigma - 0.004) / 0.01));
  const [fx, fy] = clean ? lkFlow(Yref, Y, w, h, FLOW_OPTS) : flowHalf(Yref, Y, w, h, pre);
  const aligned = { w, h, c: nb.c.map((p) => warp(p, w, h, fx, fy, true)) };
  // sharpness weight (q=20 as sharpvid.SHARP_Q): shake-blurred neighbours drop out
  let fw = Math.min(1, sharpness(Y, w, h) / (sRef + 1e-9)) ** 20;
  fw *= 1 / (1 + 0.05 * Math.abs(dist));
  const wt = robustness(ref, aligned, w, h, sigma, fw);
  return { aligned, w: wt, fw, fx, fy };
}

// ------------------------------------------------------------ FFT tiles

const T = 16, S = 8;
const REV = new Uint8Array(T);
for (let i = 0; i < T; i++) { let r = 0; for (let b = 0; b < 4; b++) if (i & (1 << b)) r |= 1 << (3 - b); REV[i] = r; }
const COS = new Float64Array(T / 2), SIN = new Float64Array(T / 2);
for (let i = 0; i < T / 2; i++) { COS[i] = Math.cos((2 * Math.PI * i) / T); SIN[i] = -Math.sin((2 * Math.PI * i) / T); }

// in-place 1D FFT of length 16 on re/im with stride; inv flips the sign
function fft16(re, im, off, st, inv) {
  for (let i = 0; i < T; i++) {
    const j = REV[i];
    if (j > i) {
      const a = off + i * st, b = off + j * st;
      let t = re[a]; re[a] = re[b]; re[b] = t; t = im[a]; im[a] = im[b]; im[b] = t;
    }
  }
  for (let size = 2; size <= T; size <<= 1) {
    const half = size >> 1, step = T / size;
    for (let s0 = 0; s0 < T; s0 += size)
      for (let k = 0; k < half; k++) {
        const wr = COS[k * step], wi = inv ? -SIN[k * step] : SIN[k * step];
        const a = off + (s0 + k) * st, b = off + (s0 + k + half) * st;
        const xr = re[b] * wr - im[b] * wi, xi = re[b] * wi + im[b] * wr;
        re[b] = re[a] - xr; im[b] = im[a] - xi; re[a] += xr; im[a] += xi;
      }
  }
}
function fft2(re, im, inv = false) {
  for (let r = 0; r < T; r++) fft16(re, im, r * T, 1, inv);
  for (let c = 0; c < T; c++) fft16(re, im, c, T, inv);
  if (inv) { const k = 1 / (T * T); for (let i = 0; i < T * T; i++) { re[i] *= k; im[i] *= k; } }
}

function padReflect(src, w, h, P, W2, H2) {
  const out = new Float32Array(W2 * H2);
  for (let y = 0; y < H2; y++) {
    let sy = y - P; sy = sy < 0 ? -sy : sy >= h ? 2 * h - 2 - sy : sy; sy = Math.max(0, Math.min(h - 1, sy));
    for (let x = 0; x < W2; x++) {
      let sx = x - P; sx = sx < 0 ? -sx : sx >= w ? 2 * w - 2 - sx : sx; sx = Math.max(0, Math.min(w - 1, sx));
      out[y * W2 + x] = src[sy * w + sx];
    }
  }
  return out;
}

function loadTile(src, W2, x0, y0, re, im) {
  for (let y = 0; y < T; y++) { const o = (y0 + y) * W2 + x0; for (let x = 0; x < T; x++) { re[y * T + x] = src[o + x]; im[y * T + x] = 0; } }
}

// Wiener merge of one channel. refP: reference plane; als: [{p: plane, fw}]
// (aligned neighbours with failed pixels already replaced by the reference).
export function wienerChannel(refP, als, w, h, c) {
  const P = S, W2 = w + 2 * P + ((S - (w % S)) % S), H2 = h + 2 * P + ((S - (h % S)) % S);
  const R = padReflect(refP, w, h, P, W2, H2), A = als.map((a) => ({ p: padReflect(a.p, w, h, P, W2, H2), fw: a.fw }));
  const nx = (W2 - T) / S + 1, ny = (H2 - T) / S + 1;
  const rr = new Float64Array(T * T), ri = new Float64Array(T * T), ar = new Float64Array(T * T), ai = new Float64Array(T * T);
  // pass 1: noise power per frequency = median over (sub-sampled) tiles of |R - A|^2 / ln2 / 2, median over frames
  const noise = new Float64Array(T * T);
  if (A.length) {
    const nt = Math.ceil(ny / 2) * Math.ceil(nx / 2);
    const perFrame = A.map(() => new Float32Array(T * T * nt));   // [freq][tile]
    let t = 0;
    for (let ty = 0; ty < ny; ty += 2) for (let tx = 0; tx < nx; tx += 2, t++) {
      loadTile(R, W2, tx * S, ty * S, rr, ri); fft2(rr, ri);
      A.forEach((a, k) => {
        loadTile(a.p, W2, tx * S, ty * S, ar, ai); fft2(ar, ai);
        const pf = perFrame[k];
        for (let f = 0; f < T * T; f++) { const dr = rr[f] - ar[f], di = ri[f] - ai[f]; pf[f * nt + t] = dr * dr + di * di; }
      });
    }
    for (let f = 0; f < T * T; f++) noise[f] = Math.max(1e-8 * T * T, median(perFrame.map((pf) => median(pf.subarray(f * nt, f * nt + t)) / Math.LN2 / 2)));
  }
  // pass 2: merge every tile, raised-cosine overlap-add
  const win = new Float64Array(T);
  for (let i = 0; i < T; i++) win[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * (i + 0.5)) / T);
  const O = new Float32Array(W2 * H2), accR = new Float64Array(T * T), accI = new Float64Array(T * T);
  for (let ty = 0; ty < ny; ty++) for (let tx = 0; tx < nx; tx++) {
    loadTile(R, W2, tx * S, ty * S, rr, ri); fft2(rr, ri);
    accR.set(rr); accI.set(ri); let ws = 1;
    // two real tiles per complex FFT: z = a + i b  ->  A = (Z + conj Z~)/2, B = (Z - conj Z~)/2i
    for (let k = 0; k < A.length; k += 2) {
      const a1 = A[k], a2 = A[k + 1];
      for (let y = 0; y < T; y++) {
        const o = (ty * S + y) * W2 + tx * S;
        for (let x = 0; x < T; x++) { ar[y * T + x] = a1.p[o + x]; ai[y * T + x] = a2 ? a2.p[o + x] : 0; }
      }
      fft2(ar, ai);
      for (let u = 0; u < T; u++) for (let v = 0; v < T; v++) {
        const f = u * T + v, g = ((T - u) % T) * T + ((T - v) % T);
        const zr = ar[f], zi = ai[f], cr = ar[g], ci = -ai[g];
        // first tile
        let xr = 0.5 * (zr + cr), xi = 0.5 * (zi + ci);
        let dr = rr[f] - xr, di = ri[f] - xi, d2 = dr * dr + di * di, Af = d2 / (d2 + c * noise[f]);
        accR[f] += a1.fw * (xr + Af * dr); accI[f] += a1.fw * (xi + Af * di);
        if (a2) {
          // (Z - conj Z~) / 2i
          xr = 0.5 * (zi - ci); xi = -0.5 * (zr - cr);
          dr = rr[f] - xr; di = ri[f] - xi; d2 = dr * dr + di * di; Af = d2 / (d2 + c * noise[f]);
          accR[f] += a2.fw * (xr + Af * dr); accI[f] += a2.fw * (xi + Af * di);
        }
      }
      ws += a1.fw + (a2 ? a2.fw : 0);
    }
    for (let f = 0; f < T * T; f++) { accR[f] /= ws; accI[f] /= ws; }
    fft2(accR, accI, true);
    for (let y = 0; y < T; y++) for (let x = 0; x < T; x++) O[(ty * S + y) * W2 + tx * S + x] += accR[y * T + x] * win[y] * win[x];
  }
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) out[y * w + x] = O[(y + P) * W2 + x + P];
  return out;
}

// ------------------------------------------------------------ whole pipeline

// frames: array of images, ri: reference index. onProgress(fraction, label).
export function enhance(frames, ri, { onProgress = () => {} } = {}) {
  const ref = frames[ri], { w, h } = ref, Yref = luma(ref);
  onProgress(0, "noise");
  const nbIdx = [ri - 1, ri + 1].filter((j) => j >= 0 && j < frames.length);
  const sigma = temporalNoise(Yref, nbIdx.map((j) => luma(frames[j])), w, h);
  const sRef = sharpness(Yref, w, h);
  const als = [];
  frames.forEach((f, i) => {
    if (i === ri) return;
    onProgress(als.length / frames.length, `align ${als.length + 1}/${frames.length - 1}`);
    als.push({ ...alignOne(ref, Yref, f, sigma, i - ri, sRef), dist: Math.abs(i - ri) });
  });
  const near = [...als].sort((a, b) => a.dist - b.dist).slice(0, 2).map((a) => ({ Y: luma(a.aligned), w: a.w }));
  const sig = noiseMap(Yref, near, w, h);
  onProgress(0.8, "merge");
  const merged = { w, h, c: [0, 1, 2].map((ch) => meanChannel(ref.c[ch], als.map((a) => ({ p: a.aligned.c[ch], w: a.w, fw: a.fw })))) };
  onProgress(0.95, "finish");
  const fin = bilateralAdaptive(merged, sig);
  onProgress(1, "done");
  return { img: { w, h, c: fin }, sigma };
}

export function mergeParts(ref, als, sigma, maskPow = 0.3) { // used by the parallel worker path
  const { w, h } = ref, c = Math.min(32, Math.max(2, (4 * sigma) / 0.004));
  return [0, 1, 2].map((ch) => wienerChannel(ref.c[ch], als.map((a) => {
    const p = new Float32Array(w * h), A = a.aligned.c[ch], Rf = ref.c[ch];
    for (let i = 0; i < p.length; i++) { const m = Math.min(1, Math.max(0, a.w[i])) ** maskPow; p[i] = m * A[i] + (1 - m) * Rf[i]; }
    return { p, fw: a.fw };
  }), w, h, c));
}

export function sharpnessOf(img) { return sharpness(luma(img), img.w, img.h); }

// robust weighted mean of one channel (what real footage scored best with):
// out = (ref + sum fw*w*aligned) / (1 + sum fw*w)
export function meanChannel(refP, items) {
  const n = refP.length, num = Float32Array.from(refP), den = new Float32Array(n).fill(1);
  for (const a of items) for (let i = 0; i < n; i++) { const wt = a.fw * a.w[i]; num[i] += wt * a.p[i]; den[i] += wt; }
  for (let i = 0; i < n; i++) num[i] /= den[i];
  return num;
}

// one channel of the merge, for running channels in parallel workers.
// items: [{p: aligned plane, w: pixel weights, fw}]
export function mergeChannel(refP, items, w, h, sigma, maskPow = 0.3) {
  const c = Math.min(32, Math.max(2, (4 * sigma) / 0.004));
  return wienerChannel(refP, items.map((a) => {
    const p = new Float32Array(w * h);
    for (let i = 0; i < p.length; i++) { const m = Math.min(1, Math.max(0, a.w[i])) ** maskPow; p[i] = m * a.p[i] + (1 - m) * refP[i]; }
    return { p, fw: a.fw };
  }), w, h, c);
}

// Adaptive bilateral (as sharpvid.adaptive_bilateral): colour sigma per pixel =
// clamp(k * local noise, lo, hi) in 1/255. sig: noise map rows matching img.
export const FINISH = { k: 8, lo: 8, hi: 40 };
export function bilateralAdaptive(img, sig, y0 = 0, y1 = img.h, ss = 3, r = 4) {
  const { w, h, c } = img, [R, G, B] = c, n = (y1 - y0) * w;
  const out = [new Float32Array(n), new Float32Array(n), new Float32Array(n)];
  const DX = [], DY = [], WS = [];
  for (let j = -r; j <= r; j++) for (let i = -r; i <= r; i++) if (i * i + j * j <= r * r) { DX.push(i); DY.push(j); WS.push(Math.exp(-(i * i + j * j) / (2 * ss * ss))); }
  const nt = DX.length, ws = Float32Array.from(WS), off = Int32Array.from(DX.map((dx, k) => DY[k] * w + dx));
  const LUTN = 2048, TMAX = 4, lut = new Float32Array(LUTN + 1);          // exp(-t^2/2), t = d / sc
  for (let i = 0; i <= LUTN; i++) { const t = (i / LUTN) * TMAX; lut[i] = Math.exp(-t * t / 2); }
  const lo = FINISH.lo / 255, hi = FINISH.hi / 255, k = FINISH.k;
  for (let y = y0; y < y1; y++) {
    const inY = y >= r && y < h - r;
    for (let x = 0; x < w; x++) {
      const p = y * w + x, r0 = R[p], g0 = G[p], b0 = B[p];
      let sc = k * sig[p]; sc = sc < lo ? lo : sc > hi ? hi : sc;
      const lk = LUTN / (TMAX * sc);
      let sr = 0, sg = 0, sb = 0, sn = 0;
      if (inY && x >= r && x < w - r) {
        for (let t = 0; t < nt; t++) {
          const q = p + off[t], rq = R[q], gq = G[q], bq = B[q];
          const d = (rq > r0 ? rq - r0 : r0 - rq) + (gq > g0 ? gq - g0 : g0 - gq) + (bq > b0 ? bq - b0 : b0 - bq), li = (d * lk) | 0;
          if (li >= LUTN) continue;
          const wt = ws[t] * lut[li];
          sr += wt * rq; sg += wt * gq; sb += wt * bq; sn += wt;
        }
      } else {
        for (let t = 0; t < nt; t++) {
          const yy = Math.min(h - 1, Math.max(0, y + DY[t])), xx = Math.min(w - 1, Math.max(0, x + DX[t])), q = yy * w + xx;
          const d = Math.abs(R[q] - r0) + Math.abs(G[q] - g0) + Math.abs(B[q] - b0), li = (d * lk) | 0;
          if (li >= LUTN) continue;
          const wt = ws[t] * lut[li];
          sr += wt * R[q]; sg += wt * G[q]; sb += wt * B[q]; sn += wt;
        }
      }
      const o = (y - y0) * w + x;
      out[0][o] = sr / sn; out[1][o] = sg / sn; out[2][o] = sb / sn;
    }
  }
  return out;
}

// Final light bilateral pass (same as sharpvid.py: 9 px window, sigma_s 3,
// colour sigma 20/255): removes blotches left by codec-copied noise.
// Process a band of rows [y0, y1) so it can be split across workers.
export function bilateral(img, y0 = 0, y1 = img.h, sc = 20 / 255, ss = 3, r = 4) {
  const { w, h, c } = img, [R, G, B] = c, n = (y1 - y0) * w;
  const out = [new Float32Array(n), new Float32Array(n), new Float32Array(n)];
  const sw = [];
  for (let j = -r; j <= r; j++) for (let i = -r; i <= r; i++) if (i * i + j * j <= r * r) sw.push([i, j, Math.exp(-(i * i + j * j) / (2 * ss * ss))]);
  // exp(-d2 / 2sc^2) via a lookup table over d2 in [0, 9 sc^2 * 4)
  const LUTN = 4096, d2max = 36 * sc * sc, lut = new Float32Array(LUTN + 1), lk = LUTN / d2max;
  for (let i = 0; i <= LUTN; i++) lut[i] = Math.exp(-(i / lk) / (2 * sc * sc));
  for (let y = y0; y < y1; y++) for (let x = 0; x < w; x++) {
    const p = y * w + x, r0 = R[p], g0 = G[p], b0 = B[p];
    let sr = 0, sg = 0, sb = 0, sn = 0;
    for (const [i, j, ws] of sw) {
      const yy = Math.min(h - 1, Math.max(0, y + j)), xx = Math.min(w - 1, Math.max(0, x + i)), q = yy * w + xx;
      const dr = R[q] - r0, dg = G[q] - g0, db = B[q] - b0;
      const d2 = dr * dr + dg * dg + db * db;
      if (d2 >= d2max) continue;
      const wt = ws * lut[(d2 * lk) | 0];
      sr += wt * R[q]; sg += wt * G[q]; sb += wt * B[q]; sn += wt;
    }
    const o = (y - y0) * w + x;
    out[0][o] = sr / sn; out[1][o] = sg / sn; out[2][o] = sb / sn;
  }
  return out;
}

// ------------------------------------------------------------ motion deblur (opt-in)

// in-place radix-2 FFT of length n (power of two) on re/im with offset/stride
function fftN(re, im, off, st, n, inv) {
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { const a = off + i * st, b = off + j * st; let t = re[a]; re[a] = re[b]; re[b] = t; t = im[a]; im[a] = im[b]; im[b] = t; }
  }
  for (let size = 2; size <= n; size <<= 1) {
    const half = size >> 1, ang = (inv ? 2 : -2) * Math.PI / size;
    for (let s0 = 0; s0 < n; s0 += size)
      for (let k = 0; k < half; k++) {
        const wr = Math.cos(ang * k), wi = Math.sin(ang * k);
        const a = off + (s0 + k) * st, b = off + (s0 + k + half) * st;
        const xr = re[b] * wr - im[b] * wi, xi = re[b] * wi + im[b] * wr;
        re[b] = re[a] - xr; im[b] = im[a] - xi; re[a] += xr; im[a] += xi;
      }
  }
}
function fft2N(re, im, n, inv = false) {
  for (let r = 0; r < n; r++) fftN(re, im, r * n, 1, n, inv);
  for (let c = 0; c < n; c++) fftN(re, im, c, n, n, inv);
  if (inv) { const k = 1 / (n * n); for (let i = 0; i < n * n; i++) { re[i] *= k; im[i] *= k; } }
}

// line-blur kernel spectrum for vector (vx, vy) on an n x n grid
function lineKernel(vx, vy, n) {
  const re = new Float64Array(n * n), im = new Float64Array(n * n);
  const L = Math.max(1, Math.ceil(Math.hypot(vx, vy) * 2) + 1);
  let tot = 0;
  for (let s = 0; s < L; s++) {
    const t = L === 1 ? 0 : s / (L - 1) - 0.5, x = t * vx, y = t * vy;
    const x0 = Math.floor(x), y0 = Math.floor(y), fx = x - x0, fy = y - y0;
    for (const [dx, dy, wt] of [[0, 0, (1 - fx) * (1 - fy)], [1, 0, fx * (1 - fy)], [0, 1, (1 - fx) * fy], [1, 1, fx * fy]]) {
      re[(((y0 + dy) % n) + n) % n * n + (((x0 + dx) % n) + n) % n] += wt; tot += wt;
    }
  }
  for (let i = 0; i < n * n; i++) re[i] /= tot;
  fft2N(re, im, n);
  return [re, im];
}

// Per-tile Wiener deconvolution along the measured motion (as sharpvid.deblur_motion):
// X = conj(K) Y / (|K|^2 + lam * D2), D2 = gradient-prior response. Only where the
// motion is large and coherent within the tile. One channel; vx, vy = px/frame.
export function deblurChannel(P, vx, vy, w, h, frac = 1.0, lam = 0.3, T = 64, minLen = 2, maxSpread = 0.2) {
  const S = T / 2, W2 = w + 2 * S + ((S - (w % S)) % S), H2 = h + 2 * S + ((S - (h % S)) % S);
  const R = padReflect(P, w, h, S, W2, H2), VX = padReflect(vx, w, h, S, W2, H2), VY = padReflect(vy, w, h, S, W2, H2);
  const nx = (W2 - T) / S + 1, ny = (H2 - T) / S + 1;
  const win = new Float64Array(T); for (let i = 0; i < T; i++) win[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * (i + 0.5)) / T);
  const d2 = new Float64Array(T * T);
  for (let u = 0; u < T; u++) for (let v = 0; v < T; v++) d2[u * T + v] = (2 - 2 * Math.cos(2 * Math.PI * u / T) + 2 - 2 * Math.cos(2 * Math.PI * v / T)) / 8 + 0.02;
  const O = new Float32Array(W2 * H2), re = new Float64Array(T * T), im = new Float64Array(T * T);
  const xs = new Float32Array(T * T / 4), ys = new Float32Array(T * T / 4);
  for (let ty = 0; ty < ny; ty++) for (let tx = 0; tx < nx; tx++) {
    const x0 = tx * S, y0 = ty * S;
    // tile median velocity and spread (subsampled 2x2)
    let k = 0;
    for (let y = 0; y < T; y += 2) for (let x = 0; x < T; x += 2) { const i = (y0 + y) * W2 + x0 + x; xs[k] = VX[i]; ys[k] = VY[i]; k++; }
    const mx = median(xs), my = median(ys);
    const sp = new Float32Array(k); for (let i = 0; i < k; i++) sp[i] = Math.hypot(xs[i] - mx, ys[i] - my);
    const spread = median(sp), vm = Math.hypot(mx, my), bx = mx * frac, by = my * frac;
    for (let y = 0; y < T; y++) for (let x = 0; x < T; x++) { re[y * T + x] = R[(y0 + y) * W2 + x0 + x]; im[y * T + x] = 0; }
    if (Math.hypot(bx, by) >= minLen && spread <= maxSpread * vm + 0.5) {
      fft2N(re, im, T);
      const [kr, ki] = lineKernel(bx, by, T);
      for (let f = 0; f < T * T; f++) {
        const den = kr[f] * kr[f] + ki[f] * ki[f] + lam * d2[f];
        const ar = (kr[f] * re[f] + ki[f] * im[f]) / den, ai = (kr[f] * im[f] - ki[f] * re[f]) / den;   // conj(K) * Y / den
        re[f] = ar; im[f] = ai;
      }
      fft2N(re, im, T, true);
    }
    for (let y = 0; y < T; y++) for (let x = 0; x < T; x++) O[(y0 + y) * W2 + x0 + x] += re[y * T + x] * win[y] * win[x];
  }
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) out[y * w + x] = Math.min(1, Math.max(0, O[(y + S) * W2 + x + S]));
  return out;
}
