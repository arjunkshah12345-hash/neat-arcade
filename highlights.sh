#!/usr/bin/env bash
# ~90s share cut: 2.5s slices at 28 evenly spaced points of the full evolution video, then 18s of the final champion.
set -euo pipefail
run="$1"; ev="$run/evolution.mp4"; fin="$run/final.mp4"; out="$run/highlights.mp4"
dur=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$ev")
tmp=$(mktemp -d); list="$tmp/list.txt"; : > "$list"
for i in $(seq 0 27); do
  t=$(python3 -c "print(round($dur*($i+0.15)/28.4,2))")
  ffmpeg -loglevel error -y -ss "$t" -i "$ev" -t 2.5 -an -c:v libx264 -preset veryfast -crf 21 -pix_fmt yuv420p -r 30 "$tmp/c$i.mp4"
  echo "file '$tmp/c$i.mp4'" >> "$list"
done
ffmpeg -loglevel error -y -ss 20 -i "$fin" -t 18 -an -c:v libx264 -preset veryfast -crf 21 -pix_fmt yuv420p -r 30 "$tmp/final.mp4"
echo "file '$tmp/final.mp4'" >> "$list"
ffmpeg -loglevel error -y -f concat -safe 0 -i "$list" -c copy -movflags +faststart "$out"
echo "$out $(ffprobe -v error -show_entries format=duration -of csv=p=0 "$out")s"
