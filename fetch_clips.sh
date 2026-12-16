#!/bin/sh
# Grab the first N frames of lossless Xiph derf clips as FFV1 ground truth.
# Streams over HTTP, so only the needed bytes are downloaded.
set -e
N=${N:-40}
cd "$(dirname "$0")/data/gt"
for c in 720p5994_stockholm_ter 720p50_parkrun_ter 720p50_shields_ter 720p50_mobcal_ter Johnny_1280x720_60 ducks_take_off_420_720p50 crowd_run_1080p50; do
  [ -f "$c.mkv" ] && continue
  echo "fetch $c"
  ffmpeg -nostdin -loglevel error -i "https://media.xiph.org/video/derf/y4m/$c.y4m" -frames:v $N -vf "scale='min(1280,iw)':-2:flags=lanczos,format=yuv420p" -c:v ffv1 "$c.mkv"
done
