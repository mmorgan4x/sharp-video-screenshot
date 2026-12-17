// Worker: runs one job from main.js on its own thread (main.js also imports
// handle() for its main-thread fallback).
// Frames travel as 8-bit RGBA {w, h, d: Uint8ClampedArray} (4x smaller than
// float planes) and become float here, so the page itself stays light.
//  {job:'noise', ref, nbs}                     -> {sigma, sRef}
//  {job:'align', ref, nb, sigma, dist, sRef}   -> {p: [R,G,B] u8 planes, w: u8 weights, fw}
//  {job:'merge', refP, items, w, h, sigma}     -> {p} float plane (robust mean, one channel)
//  {job:'noisemap', ref, nbs:[{p,w}]}          -> {sig} per-pixel noise (brightness-dependent)
//  {job:'finish', img, sig, y0, y1}            -> {c} adaptive bilateral on rows y0..y1 of img
//  {job:'deblur', p, vx, vy, w, h, frac}       -> {p} motion deblur of one channel
import { luma, temporalNoise, alignOne, meanChannel, noiseMap, sharpnessOf, bilateralAdaptive, deblurChannel } from "./sharp.js";

function toF({ w, h, d }) {
  const n = w * h, c = [new Float32Array(n), new Float32Array(n), new Float32Array(n)];
  for (let i = 0; i < n; i++) { c[0][i] = d[4 * i] / 255; c[1][i] = d[4 * i + 1] / 255; c[2][i] = d[4 * i + 2] / 255; }
  return { w, h, c };
}
const toU8 = (p) => { const o = new Uint8ClampedArray(p.length); for (let i = 0; i < p.length; i++) o[i] = p[i] * 255 + 0.5; return o; };
const fromU8 = (p) => { const o = new Float32Array(p.length); for (let i = 0; i < p.length; i++) o[i] = p[i] / 255; return o; };

export function handle(m) {
  if (m.job === "noise") {
    const ref = toF(m.ref);
    return { sigma: temporalNoise(luma(ref), m.nbs.map((n) => luma(toF(n))), ref.w, ref.h), sRef: sharpnessOf(ref) };
  }
  if (m.job === "align") {
    const ref = toF(m.ref), r = alignOne(ref, luma(ref), toF(m.nb), m.sigma, m.dist, m.sRef);
    const out = { p: r.aligned.c.map(toU8), w: toU8(r.w), fw: r.fw };
    if (Math.abs(m.dist) === 1) { out.fx = r.fx; out.fy = r.fy; }   // velocity for motion deblur
    return out;
  }
  if (m.job === "merge") {
    const items = m.items.map((a) => ({ p: fromU8(a.p), w: fromU8(a.w), fw: a.fw }));
    return { p: meanChannel(fromU8(m.refP), items) };
  }
  if (m.job === "noisemap") {
    const ref = toF(m.ref), lum = (p3) => luma({ w: ref.w, h: ref.h, c: p3.map(fromU8) });
    return { sig: noiseMap(luma(ref), m.nbs.map((n) => ({ Y: lum(n.p), w: fromU8(n.w) })), ref.w, ref.h) };
  }
  if (m.job === "finish") return { c: bilateralAdaptive(m.img, m.sig, m.y0, m.y1) };
  if (m.job === "deblur") return { p: deblurChannel(m.p, m.vx, m.vy, m.w, m.h, m.frac) };
  throw new Error("unknown job " + m.job);
}

if (typeof WorkerGlobalScope !== "undefined" && self instanceof WorkerGlobalScope) {
  self.onmessage = (e) => {
    const m = e.data;
    try {
      const r = handle(m), bufs = [];
      for (const v of Object.values(r)) {
        if (ArrayBuffer.isView(v)) bufs.push(v.buffer);
        else if (Array.isArray(v)) v.forEach((x) => ArrayBuffer.isView(x) && bufs.push(x.buffer));
      }
      self.postMessage({ id: m.id, ...r }, bufs);
    } catch (err) {
      self.postMessage({ id: m.id, error: String((err && err.stack) || err) });
    }
  };
}
