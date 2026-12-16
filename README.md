# sharp-video-screenshot

Pause a video and get a still that's cleaner than the paused frame. The tool aligns the frames around it with optical flow and merges them. It's classical signal processing, **no generative AI**, so nothing is made up.

Idea notes: github.com/mmorgan4x/ideas → `ideas/2026-12-04-sharp-video-screenshot`.

## Result in one line
On noisy, phone-like footage the screenshot is clearly cleaner: **+1.8 dB PSNR on average, up to +10 dB on very noisy clips**, ahead of OpenCV's temporal NL-means. On heavily compressed web video it **can't recover much**, and it **never makes things worse**. 2x upscaling gains only a little over Lanczos (+0.15 dB).

![talking head, noisy high-bitrate](docs/johnny_noisy.png)
![water + duck, noisy, moving](docs/ducks_noisy.png)
![tree, fast complex motion](docs/crowd_noisy.png)

## Pipeline (`sharpvid.py`)
1. **Decode** frames t−4 … t+4 (sequential decode, frame-exact).
2. **Noise estimate (temporal):** align the two nearest frames and measure the difference in flat areas. Noise the codec copies from frame to frame isn't counted, which is right, because averaging can't remove it.
3. **Align:** DIS optical flow. Half-res plus pre-blur when the frame is noisy (noise breaks patch matching; this got a static noisy clip from 29.7 to 34.5 dB, near the oracle's 34.9). Full-res when the frame is clean (sub-pixel accuracy).
4. **Robustness:** reject pixels whose aligned colour doesn't match the reference (occlusion, failed flow). The forward-backward flow check was **dropped**: in flat noisy areas the flow is off by many pixels but the colours still match, and rejecting those pixels threw away most of the denoising.
5. **Merge (1x):** HDR+-style Wiener merge over 16×16 tiles in the frequency domain (Hasinoff et al. 2016), using a per-frequency noise spectrum (codec noise is coloured). Where a frame differs from the reference by more than the noise, the reference wins. `c` scales with the noise level, so clean footage passes through untouched.
6. **Finish:** a light bilateral filter (9 px, colour σ 20/255) to remove the low-frequency blotches left by codec-copied noise. It beat NL-means h=3 on both test sets (30.81 vs 30.63 dB noisy, 26.55 vs 26.47 compressed) and is easy to port.
7. **2x (optional):** iterative back-projection (Irani & Peleg 1991) from the denoised Lanczos upscale, 10 iterations, ignoring residuals much larger than the noise.

About 7 s per 720p frame on CPU (numpy). Fine for a prototype; WebGPU and Metal ports would be far faster.

## Results
Ground truth is lossless Xiph clips (first 40 frames, 720p). Inputs are degraded with ffmpeg. Scores are the mean over frames 12/20/28. Full tables are in [docs/results](docs/results).

| set | what it simulates | paused frame | OpenCV temporal NLM | **ours** |
|---|---|---|---|---|
| `nz` 1x | phone video: sensor noise + H.264 CRF 23 (~0.27 bit/px ≈ 1080p30 @ 17 Mbps) | 28.91 dB | 30.12 | **30.75** |
| `cq` 1x | heavily compressed web video (CRF 34, no noise) | 26.37 | 26.30 | **26.45** |
| `la` 2x | half-res (pixel binning) + CRF 26, scored at full res | Lanczos 25.71 | – | **25.85** |

Ours beats OpenCV temporal NLM on 6 of 7 clips on `nz` (it loses by 0.7 dB on the static talking head, where NLM's spatial smoothing of the flat background pays off) and has higher SSIM (0.871 vs 0.858).

**Where it helps (bitrate sweep, `docs/results/sweep_crf.txt`, plain mean merge):**
- With sensor noise and decent bitrate (CRF 14–18, e.g. high-bitrate camera files or low light): +4 to +6 dB, up to +10 dB with the full pipeline (talking head 26.4 → 37.0 dB).
- At phone-typical bitrate (CRF 23): +1 to +2 dB.
- At low bitrate (CRF 28–34, typical streaming/web): about 0 dB. The codec has already thrown the detail away, and in static areas H.264 copies blocks between frames, so every frame has the *same* error and averaging can't remove it. Even an oracle (flow from the ground truth) gains only +0.15 dB.

**2x:** even under ideal conditions (uncompressed, ground-truth flow), back-projection from 9 frames gains only +0.5 to +2 dB. With compression it's about +0.15 dB. Real resolution gain needs aliasing and many sub-pixel-shifted frames, which compressed video rarely has. A small win, not a selling point.

![2x: bicubic / lanczos / ours / original](docs/mobcal_2x.png)

## Real footage (by eye, no ground truth)
Two real night videos from Wikimedia Commons, both already web-compressed (VP8, 2 and 7 Mbps). As the sweep predicts, the result is almost the same as the paused frame, and there's **no ghosting** even with a moving crowd. `realviz.py` makes these crops.

![real: moving crowd at night](docs/real_kaaba.png)
![real: street at night](docs/real_skopje.png)

Footage: "Kaaba at Night (video) - Sep 28, 2016" by Hamza Khan, CC BY 3.0; "Night in Skopje video 2015 1" by Спасимир, CC BY-SA 3.0 (crops above shared under the same licence), both via Wikimedia Commons.

## Takeaways for the product
- The honest pitch is **"clean, noise-free screenshot from your own videos"** (low light, indoor, older or action cameras, high-bitrate camera files), not "enhance a blurry Netflix/YouTube frame". On already-compressed web video there's almost nothing to recover without inventing detail, which is what AI upscalers do.
- Caveat: modern phone ISPs already denoise video temporally in good light, so the biggest gains come in low light. Next step is to test real phone clips (night, indoor).
- Denoising also smooths fine texture a little (skin, grass); see the talking-head crop. Expose a strength slider.

## Browser demo (`web/`)
Drag-and-drop page: pause a video, press Capture, compare with a slider, save the PNG. Everything runs locally in the browser; nothing is uploaded. `web/sharp.js` is a plain-JS port: pyramidal dense Lucas–Kanade flow at half resolution, colour robustness, and the Wiener merge on 16×16 FFT tiles, plus the bilateral finish. It runs in a worker pool, with a main-thread fallback.
- Scores: Node `tools/node_eval.mjs` gives +1.52 dB on `nz` (Python: +1.84; the JS Lucas–Kanade flow is a bit weaker than DIS on parkrun). In headless Chrome, a 720p capture takes about 8–12 s (noisy talking head +8.7 dB, 26.3 → 35.0).
- Run locally: `python -m http.server` in the repo root, then open http://127.0.0.1:8000/web/ (module workers need http, not file://).
- Private claude.ai copy: https://claude.ai/artifact/3LPeBAuEWJduzvBkou6o9F
- Test: `node tools/browser_test.mjs data/nz/720p5994_stockholm_ter.mp4 0.41 59.94 out/browser` (headless Chrome over CDP; the `?test=` hook captures and returns PNGs).

## Setup
```
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
./fetch_clips.sh   # lossless Xiph test clips (first 40 frames) -> data/gt
./degrade.sh       # degraded inputs: data/cq, data/nz, data/lr, data/la
```
(scikit-image/scipy aren't used: Smart App Control blocks a scipy DLL on this machine, so PSNR/SSIM are implemented in `eval.py`.)

## Use
```
.venv/Scripts/python sharpvid.py VIDEO FRAME [-r 4] [--scale 1|2] [--denoise 20] -o out.png --raw paused.png
.venv/Scripts/python sharpvid.py my_night_clip.mp4 --at 12.5 --compare side_by_side.png   # try your own video
.venv/Scripts/python eval.py --crops                 # 1x on nz + 2x on la, tables + crops in out/
.venv/Scripts/python eval.py --modes 1x --set1x cq   # compressed-only set
.venv/Scripts/python viz.py CLIP VIDEO OUT.png [cx cy size zoom]
```
`tools/` has the experiment scripts behind the numbers above (CRF sweep, flow settings, Wiener tuning, 2x upper bound). Run them from the repo root with `PYTHONPATH=.`, e.g. `PYTHONPATH=. .venv/Scripts/python tools/sweep_crf.py`.

## Next
- Real phone clips (night/indoor) and screen recordings, judged by eye (no ground truth there).
- Speed: float32 FFT / tile batching, or go straight to a WebGPU port (WebCodecs decode, flow + Wiener merge in compute shaders).
- Per-region strength (less NLM on texture), and a "pick the sharpest nearby frame" option for motion-blurred pauses.
