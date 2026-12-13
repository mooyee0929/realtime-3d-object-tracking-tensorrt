#!/usr/bin/env bash
# KITTI tracking evaluation (HOTA / MOTA / IDF1 with TrackEval) of the full C++ pipeline.
# NOT RUN YET: needs KITTI tracking (see data/README.md) and TrackEval
# (https://github.com/JonathonLuiten/TrackEval, MIT; `pip install git+https://github.com/JonathonLuiten/TrackEval`).
#
#   KITTI_ROOT=/path/to/kitti scripts/kitti_tracking_eval.sh engines/<model>_fp16.engine trt kitti
#
# Writes results/kitti_tracking/<tracker>/data/<seq>.txt and TrackEval's summary.
set -euo pipefail
MODEL="$1"; BACKEND="${2:-trt}"; LABEL_MAP="${3:-kitti}"
: "${KITTI_ROOT:?set KITTI_ROOT}"
TRK="$KITTI_ROOT/tracking/training"
NAME="rt3d_${BACKEND}_$(basename "${MODEL%.*}")"
OUT="results/kitti_tracking/trackers/kitti/kitti_2d_box_train/$NAME/data"
mkdir -p "$OUT"
BIN="${TRACK_BIN:-./build-gpu/track}"
for seq_dir in "$TRK"/image_02/*/; do
  seq="$(basename "$seq_dir")"
  "$BIN" run --images "$seq_dir" --calib "$TRK/calib/$seq.txt" --oxts "$TRK/oxts/$seq.txt" \
    --backend "$BACKEND" --model "$MODEL" --label-map "$LABEL_MAP" --kitti-out "$OUT/$seq.txt"
done
# TrackEval expects the ground truth under GT_FOLDER/label_02 plus evaluate_tracking.seqmap.
python - "$TRK" "$NAME" <<'PY'
import sys
import trackeval

trk, name = sys.argv[1], sys.argv[2]
cfg = trackeval.datasets.Kitti2DBox.get_default_dataset_config()
cfg.update({"GT_FOLDER": trk, "TRACKERS_FOLDER": "results/kitti_tracking/trackers/kitti",
            "TRACKERS_TO_EVAL": [name], "SPLIT_TO_EVAL": "training", "CLASSES_TO_EVAL": ["car", "pedestrian"]})
ev = trackeval.Evaluator(trackeval.Evaluator.get_default_eval_config())
ev.evaluate([trackeval.datasets.Kitti2DBox(cfg)],
            [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(), trackeval.metrics.Identity()])
PY
