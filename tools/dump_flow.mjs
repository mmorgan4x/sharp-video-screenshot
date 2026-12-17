// Dump JS flows (ref t vs neighbours) for python comparison: node tools/dump_flow.mjs set clip t r
import { execFileSync } from "node:child_process";
import { writeFileSync, mkdirSync } from "node:fs";
import { luma, flowHalf, FLOW_OPTS } from "../web/sharp.js";
if (process.env.FLOW) Object.assign(FLOW_OPTS, JSON.parse(process.env.FLOW));
const [set, clip, t = 20, r = 4] = process.argv.slice(2);
const path = `data/${set}/${clip}.mp4`;
const [w, h] = execFileSync("ffprobe", ["-v", "error", "-select_streams", "v", "-show_entries", "stream=width,height", "-of", "csv=p=0", path]).toString().trim().split(",").map(Number);
const buf = execFileSync("ffmpeg", ["-v", "error", "-i", path, "-vf", `select='between(n\\,${t - r}\\,${+t + +r})'`, "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], { maxBuffer: 1 << 30 });
const n = w * h, fr = [];
for (let k = 0; k * n * 3 < buf.length; k++) { const c = [0, 1, 2].map(() => new Float32Array(n)); for (let i = 0; i < n; i++) for (let ch = 0; ch < 3; ch++) c[ch][i] = buf[(k * n + i) * 3 + ch] / 255; fr.push({ w, h, c }); }
mkdirSync("out/flows", { recursive: true });
const Y0 = luma(fr[r]);
const pre = +(process.env.PRE || 1.5);
for (let k = 0; k < fr.length; k++) {
  if (k === +r) continue;
  const [fx, fy] = flowHalf(Y0, luma(fr[k]), w, h, pre);
  const o = new Float32Array(2 * n); for (let i = 0; i < n; i++) { o[2 * i] = fx[i]; o[2 * i + 1] = fy[i]; }
  writeFileSync(`out/flows/${k}.bin`, Buffer.from(o.buffer));
}
console.log(w, h);
