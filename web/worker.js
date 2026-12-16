// Worker: runs one job from main.js on its own thread.
//  {job:'noise', ref, nbs}                     -> {sigma, sRef}
//  {job:'align', ref, nb, sigma, dist, sRef}   -> {aligned, w, fw}
//  {job:'merge', refP, items, w, h, sigma}     -> {p} (one colour channel)
//  {job:'finish', img, y0, y1}                 -> {c} (bilateral on rows y0..y1)
// Images travel as {w, h, c: [Float32Array x3]} (buffers transferred).
import { luma, temporalNoise, alignOne, mergeChannel, sharpnessOf, bilateral } from "./sharp.js";

self.onmessage = (e) => {
  const m = e.data;
  try {
    if (m.job === "noise") {
      const Y = luma(m.ref);
      const sigma = temporalNoise(Y, m.nbs.map(luma), m.ref.w, m.ref.h);
      self.postMessage({ id: m.id, sigma, sRef: sharpnessOf(m.ref) });
    } else if (m.job === "align") {
      const r = alignOne(m.ref, luma(m.ref), m.nb, m.sigma, m.dist, m.sRef);
      const bufs = [...r.aligned.c.map((p) => p.buffer), r.w.buffer];
      self.postMessage({ id: m.id, aligned: r.aligned, w: r.w, fw: r.fw }, bufs);
    } else if (m.job === "finish") {
      const c = bilateral(m.img, m.y0, m.y1);
      self.postMessage({ id: m.id, c }, c.map((p) => p.buffer));
    } else if (m.job === "merge") {
      const p = mergeChannel(m.refP, m.items, m.w, m.h, m.sigma);
      self.postMessage({ id: m.id, p }, [p.buffer]);
    }
  } catch (err) {
    self.postMessage({ id: m.id, error: String(err && err.stack || err) });
  }
};
