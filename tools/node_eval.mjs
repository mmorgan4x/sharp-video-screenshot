// Score web/sharp.js against ground truth, like eval.py (1x only).
// node tools/node_eval.mjs [set=nz] [frame=20] [radius=4] [clips,comma]
import { execFileSync } from "node:child_process";
import { readdirSync } from "node:fs";
import { enhance, FLOW_OPTS, ROBUST } from "../web/sharp.js";
if (process.env.ROBUST) Object.assign(ROBUST, JSON.parse(process.env.ROBUST));
if (process.env.FLOW) Object.assign(FLOW_OPTS, JSON.parse(process.env.FLOW));

const [set = "nz", tArg = "20", rArg = "4", clipArg] = process.argv.slice(2);
const t = +tArg, r = +rArg;

function probe(path) {
  const o = execFileSync("ffprobe", ["-v", "error", "-select_streams", "v", "-show_entries", "stream=width,height", "-of", "csv=p=0", path]).toString().trim();
  const [w, h] = o.split(",").map(Number);
  return { w, h };
}
function frames(path, lo, hi) {
  const { w, h } = probe(path);
  const buf = execFileSync("ffmpeg", ["-v", "error", "-i", path, "-vf", `select='between(n\\,${lo}\\,${hi})'`, "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], { maxBuffer: 1 << 30 });
  const n = w * h, out = [];
  for (let k = 0; k * n * 3 < buf.length; k++) {
    const c = [new Float32Array(n), new Float32Array(n), new Float32Array(n)];
    for (let i = 0; i < n; i++) for (let ch = 0; ch < 3; ch++) c[ch][i] = buf[(k * n + i) * 3 + ch] / 255;
    out.push({ w, h, c });
  }
  return out;
}
function psnr(a, b, border = 8) {
  let s = 0, n = 0;
  for (let ch = 0; ch < 3; ch++) for (let y = border; y < a.h - border; y++) for (let x = border; x < a.w - border; x++) {
    const i = y * a.w + x, d = Math.min(1, Math.max(0, a.c[ch][i])) - b.c[ch][i]; s += d * d; n++;
  }
  return 10 * Math.log10(1 / (s / n));
}

const clips = clipArg ? clipArg.split(",") : readdirSync("data/gt").map((f) => f.replace(/\.mkv$/, "")).sort();
const gains = [];
for (const clip of clips) {
  const gt = frames(`data/gt/${clip}.mkv`, t, t)[0];
  const fr = frames(`data/${set}/${clip}.mp4`, Math.max(0, t - r), t + r);
  const ri = t - Math.max(0, t - r);
  const t0 = Date.now();
  const { img, sigma } = enhance(fr, ri);
  const dt = (Date.now() - t0) / 1000;
  const p0 = psnr(fr[ri], gt), p1 = psnr(img, gt);
  gains.push(p1 - p0);
  console.log(`${clip.slice(0, 22).padEnd(22)} sigma ${(sigma * 255).toFixed(1)}  raw ${p0.toFixed(2)}  js ${p1.toFixed(2)}  (${(p1 - p0 >= 0 ? "+" : "") + (p1 - p0).toFixed(2)})  ${dt.toFixed(1)}s`);
}
console.log(`mean gain ${(gains.reduce((a, b) => a + b, 0) / gains.length).toFixed(2)} dB`);
