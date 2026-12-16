# sharp-video-screenshot

Pause a video, get a screenshot sharper and cleaner than the paused frame: align the frames around it with optical flow and merge them (robust average for 1x, kernel splatting for 2x). Classical signal processing, no generative AI.

Idea notes: github.com/mmorgan4x/ideas → `ideas/2026-12-04-sharp-video-screenshot`.

## Setup
```
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
./fetch_clips.sh   # lossless Xiph test clips (first 40 frames) -> data/gt
./degrade.sh       # compressed (data/cq) and half-res (data/lr) inputs
```

## Use
```
.venv/Scripts/python sharpvid.py VIDEO FRAME [-r 4] [--scale 1|2] -o out.png
```
