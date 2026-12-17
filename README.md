# sharp-video-screenshot

Pause a video and get a still that's cleaner than the paused frame. The tool aligns the frames around it with optical flow and merges them. It's classical signal processing, **no generative AI**, so nothing is made up.

**Try it in your browser:** https://mmorgan4x.github.io/sharp-video-screenshot/ (drop in a video; nothing is uploaded).

## Result in one line
On real night and indoor footage the screenshot is clearly cleaner: **+3.3 dB on 13 real camera and phone clips** (scored against a pseudo-truth built from other frames), and **+1.9 dB on synthetic phone-like noise**. On heavily compressed web video it **can't recover much** (+0.2 dB), and it **never makes things worse**. 2x upscaling gains only a little over Lanczos (+0.16 dB).

![talking head, noisy high-bitrate](docs/johnny_noisy.png)
![water + duck, noisy, moving](docs/ducks_noisy.png)
![tree, fast complex motion](docs/crowd_noisy.png)

## Pipeline (`sharpvid.py`)
1. **Decode** frames t−6 … t+6 (sequential decode, frame-exact).
2. **Noise estimate (temporal):** align the two nearest frames and fit `median|diff|² = noise + k·gradient²` over gradient bins. The intercept is the noise; the slope is sub-pixel misalignment on texture, which a plain flat-area median mistakes for noise. Noise the codec copies from frame to frame isn't counted, which is right, because averaging can't remove it.
3. **Align:** DIS optical flow at full resolution with a light blur (σ 0.7). Above 3/255 noise it switches to half-res plus a stronger blur, because heavy noise breaks full-res patch matching.
4. **Robustness:** a pixel weight that drops where the aligned colour doesn't match the reference (k = 4·max(σ, 0.012)). The forward-backward flow check was **dropped**: in flat noisy areas the flow is off by many pixels but the colours still match.
5. **Merge:** a **robust weighted mean** of the aligned frames. An HDR+-style Wiener merge (Hasinoff et al. 2016, still in the code) was ~1 dB worse on real footage: it is too conservative when real noise is low-frequency.
6. **Noise map + finish:** noise per brightness level (camera noise is signal-dependent, and sRGB lifts it in the shadows), then a bilateral filter whose strength follows the local noise: colour σ = clamp(8·σ(x), 8, 40)/255. A fixed strength wiped out faint detail in dark scenes (window blinds in a dim room); chroma-only and residual-shrinkage variants scored worse.
7. **2x (optional):** iterative back-projection (Irani & Peleg 1991) from the denoised Lanczos upscale.

## Results
Ground truth is lossless Xiph clips (first 40 frames, 720p). Inputs are degraded with ffmpeg. Scores are the mean over frames 12/20/28. Full tables are in [docs/results](docs/results).

| set | what it simulates | paused frame | OpenCV temporal NLM | **ours** |
|---|---|---|---|---|
| `nz` 1x | phone video: sensor noise + H.264 CRF 23 (~0.27 bit/px ≈ 1080p30 @ 17 Mbps) | 28.91 dB | 30.12 | **30.82** |
| `cq` 1x | heavily compressed web video (CRF 34, no noise) | 26.37 | 26.30 | **26.57** |
| `ll` / `lh` 1x | low light: linear-light −2/−3 EV, Poisson-Gaussian sensor noise, ISP-like correlation, CRF 23 (`tools/make_lowlight.py`) | – | – | **+0.5 / +2.4 dB** |
| `la` 2x | half-res (pixel binning) + CRF 26, scored at full res | Lanczos 25.71 | – | **25.87** |

Tables in [docs/results](docs/results) (frames 12/20/28, 4 frames each side).

**Where it helps (bitrate sweep, `docs/results/sweep_crf.txt`, plain mean merge):**
- With sensor noise and decent bitrate (CRF 14–18, e.g. high-bitrate camera files or low light): +4 to +6 dB, up to +10 dB with the full pipeline (talking head 26.4 → 37.0 dB).
- At phone-typical bitrate (CRF 23): +1 to +2 dB.
- At low bitrate (CRF 28–34, typical streaming/web): about 0 dB. The codec has already thrown the detail away, and in static areas H.264 copies blocks between frames, so every frame has the *same* error and averaging can't remove it. Even an oracle (flow from the ground truth) gains only +0.15 dB.

**2x:** even under ideal conditions (uncompressed, ground-truth flow), back-projection from 9 frames gains only +0.5 to +2 dB. With compression it's about +0.15 dB. Real resolution gain needs aliasing and many sub-pixel-shifted frames, which compressed video rarely has. A small win, not a selling point.

![2x: bicubic / lanczos / ours / original](docs/mobcal_2x.png)

## Real footage
13 real originals with no ground truth: night and indoor clips from archive.org (Flickr uploads: phones, compacts, MJPEG cameras, a 4K night walk, a GoPro). **Pseudo-truth** for frame t is the per-pixel median of frames t±5…t±14, aligned with full-res DIS (`tools/real_score.py`). Those frames are disjoint from the ±4 the method uses, so their noise is independent: a filter that erases real detail is penalised, unlike on synthetic sets with smooth truth. Pixels where the far frames disagree are masked out.

| method (6-clip set) | gain vs paused frame |
|---|---|
| OpenCV temporal NL-means | +1.6 dB |
| Wiener merge (HDR+-style) | +1.4 dB |
| Wiener + fixed bilateral | +2.5 dB |
| robust mean | +3.3 dB |
| **robust mean + adaptive bilateral, k=4 robustness (now the default)** | **+4.6 dB** |

On the 13-clip set the default gains +2.9 dB with 4 frames each side and **+3.3 dB with 6** (now the default). There's no visible ghosting on fast motion (walking GoPro, panning, driving). Two Commons clips that were already web-compressed (VP8, 2–7 Mbps) barely change, as the bitrate sweep predicts:

![real: moving crowd at night](docs/real_kaaba.png)
![real: street at night](docs/real_skopje.png)

Footage: "Kaaba at Night (video) - Sep 28, 2016" by Hamza Khan, CC BY 3.0; "Night in Skopje video 2015 1" by Спасимир, CC BY-SA 3.0 (crops above shared under the same licence), both via Wikimedia Commons. The archive.org clips are used for scoring only; they're not redistributed.

## Motion blur
Merging frames removes noise, not motion blur: if every frame is smeared, so is their average. Two things do help, both classical:

1. **Sharpest nearby frame** (on by default). Camera shake blurs some frames far more than others, so the reference becomes the sharpest frame within ±2 (at most ~80 ms away), and neighbours are weighted by (sharpness ratio)^20 so blurred ones drop out of the merge. On a synthetic shake set (per-frame random tremor paths up to 14 px, `tools/make_shake.py`) the sharpest frame alone gains **+1.7 dB**. Fourier Burst Accumulation (Delbracio & Sapiro 2015) was tried too (`merge_fba`) and was slightly worse (+1.4).
2. **Motion deblur** (opt-in: `--deblur`, or the "Motion deblur" control on the page). Blur from a pan or a moving subject is the same in every frame, so the frames can't undo it. Instead the pipeline deconvolves along the measured motion: per 64×64 tile, a line kernel from the median optical-flow velocity times the shutter fraction, then Wiener deconvolution with a gradient prior. Only tiles with large, coherent motion are touched. On a continuous motion-blur set (each sharp frame integrated along its true motion over a full-frame shutter, `tools/make_motion2.py`): **+1.4 to +2.4 dB on panning clips**, +0.7 on average, small or chaotic motion left alone. It's off by default because on sharp footage that moves (fast shutter) it only adds ringing (−1 dB at full strength). The shutter fraction isn't in the file, so "strong" assumes a full-frame shutter (typical at night) and "light" half.

![motion deblur: paused / deblurred / original](docs/motion_deblur.png)

What can't be done without inventing detail: fine texture inside a long smear, where the blur has zeroed those frequencies in every frame.

## Takeaways for the product
- The honest pitch is **"clean, noise-free screenshot from your own videos"** (low light, indoor, older or action cameras, high-bitrate camera files), not "enhance a blurry Netflix/YouTube frame". On already-compressed web video there's almost nothing to recover without inventing detail, which is what AI upscalers do.
- Modern cameras already denoise in-camera, so measured noise in real clips is small (0.1–2/255), yet merging still gains about 3 dB: what's left is low-frequency and codec noise that only other frames can average out.
- The spatial finish follows the measured noise, so texture survives where noise is low. A strength slider is still worth adding.

## Browser demo (`web/`)
Live at **https://mmorgan4x.github.io/sharp-video-screenshot/** (the `gh-pages` branch is `web/`; redeploy with `./deploy_pages.sh`). Pause a video, press Capture, compare with a slider, save the PNG. Everything runs locally in the browser; nothing is uploaded.
- `web/sharp.js` is a plain-JS port of the same pipeline: pyramidal dense Lucas–Kanade at half resolution **plus a 3-iteration full-res refinement**, which beats OpenCV DIS (at half res) on 3 of 4 test clips by +0.65 to +1.45 dB of alignment PSNR. Then robustness, robust mean, noise map and the adaptive bilateral. It runs in a worker pool, with a main-thread fallback.
- Memory: frames travel as 8-bit and are released as soon as they're aligned; phones work at 720p with 4 frames each side, desktops at up to 1080p with 6. (A first version used about 1 GB at 1080p and made tabs reload.)
- Scores: Node `tools/node_eval.mjs` gives +1.80 dB on `nz` and +0.17 on `cq`. In headless Chrome a 720p capture takes about 8 s.
- Run locally: `python -m http.server` in the repo root, then open http://127.0.0.1:8000/web/ (module workers need http, not file://).
- Test: `node tools/browser_test.mjs data/nz/720p5994_stockholm_ter.mp4 0.41 59.94 out/browser` (headless Chrome over CDP; the `?test=` hook captures and returns PNGs).

## Setup
```
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
./fetch_clips.sh   # lossless Xiph test clips (first 40 frames) -> data/gt
./degrade.sh       # degraded inputs: data/cq, data/nz, data/lr, data/la
PYTHONPATH=. .venv/Scripts/python tools/make_lowlight.py                               # data/ll + data/llgt
PYTHONPATH=. .venv/Scripts/python tools/make_lowlight.py --ev 3 --full-well 300 --tag lh  # data/lh + data/lhgt
```
(scikit-image/scipy aren't used: Smart App Control blocks a scipy DLL on this machine, so PSNR/SSIM are implemented in `eval.py`.)

## Use
```
.venv/Scripts/python sharpvid.py VIDEO FRAME [-r 4] [--scale 1|2] -o out.png --raw paused.png
.venv/Scripts/python sharpvid.py my_night_clip.mp4 --at 12.5 --compare side_by_side.png   # try your own video
.venv/Scripts/python eval.py --crops                 # 1x on nz + 2x on la, tables + crops in out/
.venv/Scripts/python eval.py --modes 1x --set1x cq   # compressed-only set
.venv/Scripts/python viz.py CLIP VIDEO OUT.png [cx cy size zoom]
```
`tools/` has the experiment scripts behind the numbers above: CRF sweep, flow comparison (`cmp_flow.py`, `dump_flow.mjs`), real-footage scoring (`real_score.py`, `real_sheet.py`) and the tuning runs. Run them from the repo root with `PYTHONPATH=.` (or `".;tools"` for scripts that import `real_score`).

## Next
- More real low-light phone clips, especially recent iPhone/Pixel night video.
- Speed: WebGPU for flow and merge; WebCodecs for frame-exact decode on Safari.
- Blind shutter-fraction estimate for motion deblur, so it could be on by default.
