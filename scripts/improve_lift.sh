#!/usr/bin/env bash
# Camera-only 3-D lifting from dense depth (stereo / monocular network), same protocol as the
# LiDAR study (scripts/kitti_lidar.sh): every design choice and noise parameter is fitted on the
# 10 training sequences, the 11 validation sequences are only scored.
#   1. lift_eval (train): the four point-cluster designs, along-ray offsets and noise fitted.
#   2. late fusion with the camera height prior: noise scale x consistency check chosen on the
#      training sequences with oracle boxes (TrackEval).
#   3. lift_eval (val): BEV error vs the labelled 3-D centre, by range bin.
#   4. TrackEval (val) with the cached TensorRT FP16 detections.
# Usage: scripts/improve_lift.sh <name> <depth dir> [track]   (repository root, CPU only)
#   "track" reruns only step 4 with the parameters already fitted (results/.../params.txt).
set -euo pipefail
NAME="$1"; DEPTH="$2"; ONLY="${3:-}"
source scripts/env_greatlakes.sh
PY="$RT3D_PY"
export PYTHONPATH=src
export KITTI_ROOT="${KITTI_ROOT:-/scratch/cse584f26_class_root/cse584f26_class/$USER/kitti/tracking}"
BIN=build-improve
OUT=results/improve/lift/$NAME
LOCAL="${TMPDIR:-/tmp}/rt3d_lift_${NAME}_${SLURM_JOB_ID:-local}"
mkdir -p "$OUT" "$LOCAL"
seqs() { "$PY" -c "from rt3d.kitti import TRACKING_${1}_SEQS as s; print(','.join(s))"; }
DESIGNS="near:fixed mode:fixed near:extent mode:extent"
spec() { local o=""; for d in $DESIGNS; do o="$o,$d:$1:$2"; done; echo "${o#,}"; }
LE=("$BIN/lift_eval" --kitti-root "$KITTI_ROOT" --points-from-depth "$DEPTH")
if [ "$ONLY" != track ]; then
"${LE[@]}" --seqs "$(seqs TRAIN)" --lidar-variants "$(spec 0 0)" --out "$OUT/lift_train_uncalibrated.json"
CAL="$("$PY" scripts/lidar_design.py calibrate "$OUT/lift_train_uncalibrated.json")"
"${LE[@]}" --seqs "$(seqs TRAIN)" --lidar-variants "$CAL" --out "$OUT/lift_train.json"
read -r -a FLAGS < <("$PY" scripts/lidar_design.py choose "$OUT/lift_train.json" "$CAL")
for k in 1 3 10; do
  for c in 0 0.15 0.3; do
    "$PY" -m rt3d.kitti_track_eval --split train --dets oracle --name "${NAME}_fusion_k${k}_c${c}" \
      --variants cv_depth_fusion --depth-root "$DEPTH" \
      --extra "${FLAGS[*]} --lidar-std-scale $k --lidar-check-rel $c" \
      --track-bin "$BIN/track_dets" --work "$LOCAL" --out "$LOCAL/fusion_k${k}_c${c}.json" | tail -1
  done
done
read -r -a FUSION < <("$PY" scripts/lidar_design.py choose-fusion "$OUT/fusion_selection.json" \
  "$LOCAL"/fusion_k*_c*.json)
FLAGS+=("${FUSION[@]}")
echo "${FLAGS[*]}" | tee "$OUT/params.txt"
"${LE[@]}" --seqs "$(seqs VAL)" "${FLAGS[@]}" --lidar-variants "$CAL" --out "$OUT/lift_val.json"
fi
read -r -a FLAGS < "$OUT/params.txt"
DETS=results/raw/kitti_dets/trt_fp16
"$PY" -m rt3d.kitti_track_eval --dets "$DETS" --name "trt_fp16_$NAME" \
  --variants cv_lift_height_prior,depth --depth-root "$DEPTH" --extra "${FLAGS[*]}" \
  --track-bin "$BIN/track_dets" --work "$LOCAL" --out "$OUT/track_trt_fp16.json"
rm -rf "$LOCAL"
