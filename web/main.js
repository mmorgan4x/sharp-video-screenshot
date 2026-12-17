// UI: load a local video, pause, grab frames around the pause, enhance in workers.
// Nothing leaves the browser.
const $ = (s) => document.querySelector(s);
const video = $("#video"), drop = $("#drop"), file = $("#file"), go = $("#go"), statusEl = $("#status"), bar = $("#bar");
const radiusSel = $("#radius"), fpsIn = $("#fps"), out = $("#out"), cmp = $("#cmp"), slider = $("#slider"), dl = $("#download"), dlRaw = $("#download-raw");
// phones and low-memory devices work at 720p: the page must stay well inside
// the tab's memory budget or the browser kills and reloads it
const LOW_MEM = (navigator.deviceMemory || 8) <= 4 || /iPhone|iPad|iPod|Android/i.test(navigator.userAgent);
const MAX_PIXELS = LOW_MEM ? 1280 * 720 : 1920 * 1080;
let workers = [], fpsSamples = [];

// --------------------------------------------------------- loading
function load(f) {
  if (!f) return;
  video.src = URL.createObjectURL(f);
  document.body.classList.add("loaded");
  setTimeout(() => video.scrollIntoView({ behavior: "smooth", block: "start" }), 50);
  out.hidden = true;
  fpsSamples = [];
  status(`${f.name}: play or scrub to the moment you want, pause, then press Capture.`);
}
file.onchange = () => load(file.files[0]);
drop.onclick = () => file.click();
drop.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); file.click(); } };
drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("over"); };
drop.ondragleave = () => drop.classList.remove("over");
drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove("over"); load(e.dataTransfer.files[0]); };

// frame-rate detection while the video plays (requestVideoFrameCallback)
function watchFps() {
  if (!("requestVideoFrameCallback" in HTMLVideoElement.prototype)) return;
  let last = null;
  const cb = (_, md) => {
    if (last && !video.paused) {
      const d = (md.mediaTime - last.mediaTime) / Math.max(1, md.presentedFrames - last.presentedFrames);
      if (d > 0.004 && d < 0.2) {
        fpsSamples.push(d);
        if (fpsSamples.length > 4) {
          const s = [...fpsSamples].sort((a, b) => a - b), med = s[s.length >> 1];
          fpsIn.value = (1 / med).toFixed(2);
        }
      }
    }
    last = md;
    video.requestVideoFrameCallback(cb);
  };
  video.requestVideoFrameCallback(cb);
}
watchFps();
// more frames help (real footage: 4 -> 6 frames each side = +0.4 dB); phones keep 4 for memory/time
radiusSel.value = LOW_MEM ? "4" : "6";

function status(s) { statusEl.textContent = s; }
function progress(f) { bar.style.width = `${Math.round(f * 100)}%`; }

// --------------------------------------------------------- frame grabbing
const grabCanvas = document.createElement("canvas");
const gctx = grabCanvas.getContext("2d", { willReadFrequently: true });

function seek(t) {
  return new Promise((res) => {
    let done = false;
    const finish = (md) => { if (!done) { done = true; res(md || null); } };
    video.addEventListener("seeked", () => {
      if ("requestVideoFrameCallback" in video) {
        video.requestVideoFrameCallback((_, md) => finish(md));
        setTimeout(() => finish(null), 400);   // paused seeks may not fire a callback
      } else finish(null);
    }, { once: true });
    video.currentTime = t;
  });
}

function sizeFor(w, h) {
  const k = Math.min(1, Math.sqrt(MAX_PIXELS / (w * h)));
  return [Math.round(w * k) & ~1, Math.round(h * k) & ~1];
}

async function grabFrames(t0, r, fps) {
  const [w, h] = sizeFor(video.videoWidth, video.videoHeight);
  grabCanvas.width = w; grabCanvas.height = h;
  const frames = [], seen = new Set();
  let ri = -1;
  for (let k = -r; k <= r; k++) {
    const t = t0 + k / fps;
    if (t < 0 || t > video.duration) continue;
    const md = await seek(t);
    gctx.drawImage(video, 0, 0, w, h);
    const d = gctx.getImageData(0, 0, w, h).data;
    // skip duplicates (a seek that landed on the same frame)
    let hsh = 0; for (let i = 0; i < d.length; i += 997) hsh = (hsh * 31 + d[i]) | 0;
    const key = md ? md.mediaTime.toFixed(4) : String(hsh);
    if (seen.has(key)) continue;
    seen.add(key);
    if (k === 0) ri = frames.length;
    frames.push({ w, h, d: new Uint8ClampedArray(d) });
    status(`Reading frames… ${frames.length}`);
    progress(0.1 * (k + r + 1) / (2 * r + 1));
  }
  await seek(t0);
  return { frames, ri, w, h };
}

// --------------------------------------------------------- worker pool
function pool() {
  if (workers.length) return workers;
  const n = Math.max(2, Math.min(8, (navigator.hardwareConcurrency || 4) - 1));
  for (let i = 0; i < n; i++) {
    const wk = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
    wk.busy = null;
    workers.push(wk);
  }
  return workers;
}
let jobId = 0, noWorkers = new URLSearchParams(location.search).has("noworkers"), lib = null;
// main-thread fallback, for hosts that block workers (same code as the worker)
async function runHere(m) {
  lib = lib || await import("./worker.js");
  return lib.handle(m);
}
function run(msg, transfer = []) {
  if (noWorkers) return new Promise((r) => setTimeout(r, 0)).then(() => runHere(msg));
  return new Promise((res, rej) => {
    let ws;
    try { ws = pool(); } catch (e) { noWorkers = true; return runHere(msg).then(res, rej); }
    const tryStart = () => {
      if (noWorkers) return runHere(msg).then(res, rej);
      const wk = ws.find((w) => !w.busy);
      if (!wk) return setTimeout(tryStart, 20);
      const id = ++jobId;
      wk.busy = id;
      wk.onmessage = (e) => {
        wk.busy = null;
        e.data.error ? rej(new Error(e.data.error)) : res(e.data);
      };
      wk.onerror = (e) => {   // worker could not start here: fall back to this thread
        e.preventDefault?.();
        console.warn("worker failed, running on main thread", e.message);
        noWorkers = true; wk.busy = null;
        runHere(msg).then(res, rej);
      };
      // transfer only when workers work: a failed worker must not swallow the buffers
      wk.postMessage({ ...msg, id }, []);
    };
    tryStart();
  });
}

// --------------------------------------------------------- pipeline
async function capture() {
  if (!video.src) return;
  video.pause();
  go.disabled = true;
  const t0 = video.currentTime, r = +radiusSel.value, fps = +fpsIn.value || 30;
  const t = performance.now();
  try {
    let { frames, ri, w, h } = await grabFrames(t0, r, fps);
    const ri0 = ri;
    if (frames.length < 2) throw new Error("Could not read neighbouring frames (seeking failed).");
    // motion blur: use the sharpest frame within +-2 as the reference (camera
    // shake blurs some frames much more than others; on a shake-blur test set
    // this alone is +1.7 dB). The moment moves by at most 2 frames.
    let shift = 0;
    if ($("#lucky").checked) {
      const sh = (f) => { // Laplacian energy on half-res luma (noise mostly averaged out)
        const W = f.w >> 1, H = f.h >> 1, Y = new Float32Array(W * H);
        for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
          let s = 0; for (const [dx, dy] of [[0, 0], [1, 0], [0, 1], [1, 1]]) { const i = 4 * ((2 * y + dy) * f.w + 2 * x + dx); s += 0.299 * f.d[i] + 0.587 * f.d[i + 1] + 0.114 * f.d[i + 2]; }
          Y[y * W + x] = s / 4;
        }
        let e = 0; for (let y = 1; y < H - 1; y++) for (let x = 1; x < W - 1; x++) { const i = y * W + x, l = Y[i - 1] + Y[i + 1] + Y[i - W] + Y[i + W] - 4 * Y[i]; e += l * l; }
        return e;
      };
      let best = -1, bi = ri;
      for (let i = Math.max(0, ri - 2); i <= Math.min(frames.length - 1, ri + 2); i++) { const v = sh(frames[i]); if (v > best * 1.03 || (i === ri && v >= best / 1.03)) { best = Math.max(best, v); bi = i; } }
      shift = bi - ri; ri = bi;
    }
    const ref = frames[ri], paused = frames[ri0];   // compare against what was paused on
    status("Measuring noise…"); progress(0.12);
    const nbs = [ri - 1, ri + 1].filter((j) => j >= 0 && j < frames.length).map((j) => frames[j]);
    const { sigma, sRef } = await run({ job: "noise", ref, nbs });
    let done = 0;
    status(`Aligning ${frames.length - 1} frames…`);
    const als = await Promise.all(frames.map((f, i) => i === ri ? null :
      run({ job: "align", ref, nb: f, sigma, dist: i - ri, sRef }).then((a) => {
        frames[i] = null;                       // release the source frame
        done++; progress(0.12 + 0.6 * done / (frames.length - 1));
        status(`Aligning frames… ${done}/${frames.length - 1}`);
        return a;
      })));
    status("Merging…");
    const list = als.filter(Boolean);
    const nearest = als.map((a, i) => a && { a, d: Math.abs(i - ri) }).filter(Boolean).sort((x, y) => x.d - y.d).slice(0, 2);
    const velo = als.map((a, i) => a && a.fx && [i - ri, { fx: a.fx, fy: a.fy }]).filter(Boolean);
    const noiseJob = run({ job: "noisemap", ref, nbs: nearest.map(({ a }) => ({ p: a.p, w: a.w })) });
    const refPlane = (ch) => { const p = new Uint8ClampedArray(w * h); for (let i = 0; i < p.length; i++) p[i] = ref.d[4 * i + ch]; return p; };
    const chans = await Promise.all([0, 1, 2].map((ch) => run({
      job: "merge", refP: refPlane(ch), w, h, sigma,
      items: list.map((a) => ({ p: a.p[ch], w: a.w, fw: a.fw })),
    })));
    const { sig } = await noiseJob;
    list.length = 0; als.length = 0;
    status("Finishing…"); progress(0.92);
    // each band gets only its rows plus a 4-row margin (the bilateral radius)
    const merged = chans.map((m) => m.p), bands = 4, step = Math.ceil(h / bands), M = 4;
    const parts = await Promise.all(Array.from({ length: bands }, (_, b) => {
      const y0 = b * step, y1 = Math.min(h, y0 + step), top = Math.max(0, y0 - M), bot = Math.min(h, y1 + M);
      const img = { w, h: bot - top, c: merged.map((p) => p.slice(top * w, bot * w)) };
      return run({ job: "finish", img, sig: sig.slice(top * w, bot * w), y0: y0 - top, y1: y1 - top });
    }));
    const fin = [0, 1, 2].map((ch) => { const p = new Float32Array(w * h); parts.forEach((pt, b) => p.set(pt.c[ch], b * step * w)); return p; });
    // optional motion deblur along the measured velocity (pan / moving subject)
    const frac = +$("#deblur").value;
    let deblurred = false;
    if (frac > 0) {
      const vxs = [], vys = [];
      for (const [d, a] of velo) { const sgn = Math.sign(d); vxs.push(a.fx.map((v) => v * sgn)); vys.push(a.fy.map((v) => v * sgn)); }
      if (vxs.length) {
        status("Removing motion blur…"); progress(0.96);
        const vx = vxs.length === 2 ? vxs[0].map((v, i) => (v + vxs[1][i]) / 2) : vxs[0];
        const vy = vys.length === 2 ? vys[0].map((v, i) => (v + vys[1][i]) / 2) : vys[0];
        const out = await Promise.all([0, 1, 2].map((ch) => run({ job: "deblur", p: fin[ch], vx, vy, w, h, frac })));
        out.forEach((o, ch) => { fin[ch] = o.p; });
        deblurred = true;
      }
    }
    progress(1);
    show(paused, { w, h, c: fin }, w, h);
    const secs = ((performance.now() - t) / 1000).toFixed(1);
    const db = deblurred ? " Motion deblur applied." : "";
    const moved = shift ? ` Used the sharpest nearby frame (${shift > 0 ? "+" : ""}${shift}, ${Math.round(Math.abs(shift) / fps * 1000)} ms ${shift > 0 ? "later" : "earlier"}).` : "";
    status(`Done in ${secs}s: ${frames.length} frames merged, noise ≈ ${(sigma * 255).toFixed(1)}/255${sigma * 255 < 1 ? " (little noise to remove)" : ""}.${moved}${db} Drag the slider to compare.`);
  } catch (e) {
    console.error(e);
    status("Error: " + e.message);
  } finally {
    go.disabled = false;
  }
}
go.onclick = capture;

// --------------------------------------------------------- output
function toCanvas(img) {
  const c = document.createElement("canvas"); c.width = img.w; c.height = img.h;
  const ctx = c.getContext("2d"), id = ctx.createImageData(img.w, img.h), d = id.data;
  for (let i = 0, n = img.w * img.h; i < n; i++) {
    d[4 * i] = Math.round(Math.min(1, Math.max(0, img.c[0][i])) * 255);
    d[4 * i + 1] = Math.round(Math.min(1, Math.max(0, img.c[1][i])) * 255);
    d[4 * i + 2] = Math.round(Math.min(1, Math.max(0, img.c[2][i])) * 255);
    d[4 * i + 3] = 255;
  }
  ctx.putImageData(id, 0, 0);
  return c;
}
let before = null, after = null;
function show(raw, res, w, h) {
  before = document.createElement("canvas"); before.width = w; before.height = h;
  before.getContext("2d").putImageData(new ImageData(new Uint8ClampedArray(raw.d), w, h), 0, 0);
  after = toCanvas(res);
  cmp.width = w; cmp.height = h;
  out.hidden = false;
  draw();
  after.toBlob((b) => { const u = URL.createObjectURL(b); dl.href = u; dl.download = "sharp-frame.png"; $("#img-after").src = u; });
  before.toBlob((b) => { const u = URL.createObjectURL(b); dlRaw.href = u; dlRaw.download = "paused-frame.png"; $("#img-before").src = u; });
  out.scrollIntoView({ behavior: "smooth" });
}
function draw() {
  if (!before) return;
  const ctx = cmp.getContext("2d"), x = Math.round(cmp.width * slider.value / 100);
  ctx.drawImage(before, 0, 0);
  ctx.drawImage(after, x, 0, cmp.width - x, cmp.height, x, 0, cmp.width - x, cmp.height);
  ctx.fillStyle = "#fff"; ctx.fillRect(x - 1, 0, 2, cmp.height);
}
slider.oninput = draw;
// zoom: click the image to toggle 1:1 pixels
cmp.onclick = () => cmp.classList.toggle("zoom");

// --------------------------------------------------------- automated test hook
// ?test=<video url>&t=<seconds>&fps=<fps>: load, capture, expose PNGs on window.__test
(async () => {
  const q = new URLSearchParams(location.search);
  if (!q.get("test")) return;
  const b = await (await fetch(q.get("test"))).blob();
  load(new File([b], "test.mp4"));
  await new Promise((r) => video.addEventListener("loadeddata", r, { once: true }));
  if (q.get("fps")) fpsIn.value = q.get("fps");
  if (q.get("deblur")) $("#deblur").value = q.get("deblur");
  if (q.get("lucky") === "0") $("#lucky").checked = false;
  await seek(+q.get("t") || 0);
  await capture();
  window.__test = { status: statusEl.textContent, after: after && after.toDataURL("image/png"), before: before && before.toDataURL("image/png") };
})();
