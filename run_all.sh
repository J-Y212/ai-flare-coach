#!/usr/bin/env bash
# Full pipeline: download -> pose + auto-segment + auto-label -> train -> evaluate.
# Usage: bash run_all.sh            (env: FPS=15 MODE=balanced DEVICE=cpu)
set -euo pipefail
FPS=${FPS:-15}; MODE=${MODE:-balanced}; DEVICE=${DEVICE:-cpu}
python -m flare_pose.download -o videos/
python -m flare_pose.harvest videos/*.mp4 -o data/ --fps "$FPS" --mode "$MODE" --device "$DEVICE"
# Optional extra real keypoints from the BRACE dataset (no video needed)
if [ ! -d brace/raw ]; then
  mkdir -p brace && curl -L -o brace/dataset.zip https://github.com/dmoltisanti/brace/releases/download/v1.0/dataset.zip \
    && (cd brace && unzip -q dataset.zip) && python tools/brace_to_raw.py brace/dataset brace/raw powermove >/dev/null || true
fi
[ -d brace/raw ] && python -m flare_pose.harvest brace/raw/*.raw.npz --from-raw -o data_brace/ || true
DIRS="data/"; [ -f data_brace/labels.csv ] && DIRS="data/ data_brace/"
python -m flare_pose.train $DIRS -o runs/coach
echo "Review auto labels: open data/review.html ; fix in data/labels.csv (override column), then re-run train."
