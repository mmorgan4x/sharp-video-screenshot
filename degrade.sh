#!/bin/sh
# Make degraded test inputs from the lossless ground truth.
#  cq/  : same size, heavy H.264 compression (blocky web video)   -> score the 1x output
#  nz/  : same size, sensor-like noise (luma+chroma, sigma ~5/255) + H.264 CRF 23 (~0.27 bit/pixel, like phone 1080p30 at 17 Mbps) -> 1x
#  la/  : half size by pixel averaging (like sensor binning: more aliasing) + CRF 26 -> 2x
#  lr/  : half size + moderate H.264 compression (low-res video)  -> score the 2x output
set -e
cd "$(dirname "$0")/data"
mkdir -p cq nz lr la
for f in gt/*.mkv; do
  n=$(basename "$f" .mkv)
  [ -f "cq/$n.mp4" ] || ffmpeg -nostdin -loglevel error -i "$f" -c:v libx264 -preset medium -crf ${CQ_CRF:-34} -g 250 -pix_fmt yuv420p "cq/$n.mp4"
  [ -f "nz/$n.mp4" ] || ffmpeg -nostdin -loglevel error -i "$f" -vf "noise=c0s=${NZ:-12}:c1s=${NZ:-12}:c2s=${NZ:-12}:allf=t" -c:v libx264 -preset medium -crf ${NZ_CRF:-23} -g 250 -pix_fmt yuv420p "nz/$n.mp4"
  [ -f "lr/$n.mp4" ] || ffmpeg -nostdin -loglevel error -i "$f" -vf "scale=iw/2:ih/2:flags=bicubic" -c:v libx264 -preset medium -crf ${LR_CRF:-26} -g 250 -pix_fmt yuv420p "lr/$n.mp4"
  [ -f "la/$n.mp4" ] || ffmpeg -nostdin -loglevel error -i "$f" -vf "scale=iw/2:ih/2:flags=area" -c:v libx264 -preset medium -crf ${LR_CRF:-26} -g 250 -pix_fmt yuv420p "la/$n.mp4"
done
