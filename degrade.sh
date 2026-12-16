#!/bin/sh
# Make degraded test inputs from the lossless ground truth.
#  cq/  : same size, heavy H.264 compression (blocky web video)   -> score the 1x output
#  lr/  : half size + moderate H.264 compression (low-res video)  -> score the 2x output
set -e
cd "$(dirname "$0")/data"
mkdir -p cq lr
for f in gt/*.mkv; do
  n=$(basename "$f" .mkv)
  [ -f "cq/$n.mp4" ] || ffmpeg -nostdin -loglevel error -i "$f" -c:v libx264 -preset medium -crf ${CQ_CRF:-34} -g 250 -pix_fmt yuv420p "cq/$n.mp4"
  [ -f "lr/$n.mp4" ] || ffmpeg -nostdin -loglevel error -i "$f" -vf "scale=iw/2:ih/2:flags=bicubic" -c:v libx264 -preset medium -crf ${LR_CRF:-26} -g 250 -pix_fmt yuv420p "lr/$n.mp4"
done
