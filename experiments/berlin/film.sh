#!/usr/bin/env bash
# Encode the 180-frame loops produced by the Berlin camera path.
set -euo pipefail

src=${1:?Pass the render directory}
out=${2:?Pass a new output directory}
mkdir -p "$(dirname "$out")"
mkdir "$out"

ffmpeg -nostdin -v error -framerate 30 -i "$src/images/living-%04d.jpg" \
  -vf "fps=15,scale=864:486:flags=lanczos,format=yuv420p" \
  -c:v libwebp_anim -quality 74 -loop 0 -threads 3 "$out/living.webp"

# A loop travels out and back. Use its outbound half for each shot in the film.
inputs=()
filter=""
index=0
for shot in living dining doorway hall bedroom study library; do
  inputs+=(-framerate 30 -t 3 -i "$src/images/$shot-%04d.jpg")
  filter+="[$index:v]"
  index=$((index+1))
done
ffmpeg -nostdin -v error "${inputs[@]}" -filter_complex "${filter}concat=n=7:v=1:a=0,format=yuv420p[out]" \
  -map "[out]" -movflags +faststart -threads 4 -preset medium -crf 18 "$out/berlin.mp4"
