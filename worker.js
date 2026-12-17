// Worker: runs one job from main.js on its own thread (main.js also imports
// handle() for its main-thread fallback).
// Frames travel as 8-bit RGBA {w, h, d: Uint8ClampedArray} (4x smaller than
// float planes) and become float here, so the page itself stays light.
//  {job:'noise', ref, nbs}                     -> {sigma, sRef}
//  {job:'align', ref, nb, sigma, dist, sRef}   -> {p: [R,G,B] u8 planes, w: u8 weights, fw}
//  {job:'merge', refP, items, w, h, sigma}     -> {p} float plane (one colour channel)
//  {job:'finish', img, y0, y1}                 -> {c} bilateral on rows y0..y1 of img
import { luma, temporalNoise, alignOne, mergeChannel, sharpnessOf, bilateral } from "./sharp.js";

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
    return { p: r.aligned.c.map(toU8), w: toU8(r.w), fw: r.fw };
  }
  if (m.job === "merge") {
    const items = m.items.map((a) => ({ p: fromU8(a.p), w: fromU8(a.w), fw: a.fw }));
    return { p: mergeChannel(fromU8(m.refP), items, m.w, m.h, m.sigma) };
  }
  if (m.job === "finish") return { c: bilateral(m.img, m.y0, m.y1) };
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
