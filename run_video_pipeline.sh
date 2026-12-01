#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

jobs=${MAX_PARALLEL_JOBS:-4}
if ! [[ $jobs =~ ^[1-9][0-9]*$ ]]; then
    echo "MAX_PARALLEL_JOBS must be a positive integer." >&2
    exit 2
fi

videos=$(python - "$@" <<'PY'
import json
import sys
from pathlib import Path

video_ids = sys.argv[1:] or Path("first_100_videos.txt").read_text(encoding="utf-8").split()
selected = dict.fromkeys(video_ids)
with open("data/web_100.json", encoding="utf-8") as source:
    annotations = json.load(source)
unknown = selected.keys() - annotations.keys()
if unknown:
    sys.exit("Unknown Web video(s): " + ", ".join(sorted(unknown)))
if not selected:
    sys.exit("No videos in first_100_videos.txt")
print(*selected, sep="\n")
PY
)

process_video() (
    video=$1
    trap 'rm -rf -- "data/frames/$video"' EXIT
    echo "Processing $video"
    if ! python preprocessing/download_hf_frames.py "$video"; then
        echo "[$video] Download failed" >&2
        return 1
    fi
    if ! python process_full_video.py "$video"; then
        echo "[$video] Graph memory building failed" >&2
        return 1
    fi
    if ! python reason.py -- "$video"; then
        echo "[$video] Reasoning failed" >&2
        return 1
    fi
    echo "[$video] Done"
)

batch_pids=()
failed=0
wait_for_batch() {
    local pid
    for pid in "${batch_pids[@]}"; do
        wait "$pid" || failed=1
    done
    batch_pids=()
}

while IFS= read -r video; do
    process_video "$video" &
    batch_pids+=("$!")
    if ((${#batch_pids[@]} == jobs)); then
        wait_for_batch
    fi
done <<< "$videos"
if ((${#batch_pids[@]})); then
    wait_for_batch
fi
if ((failed)); then
    echo "Pipeline failed." >&2
    exit 1
fi
echo "Pipeline complete."
