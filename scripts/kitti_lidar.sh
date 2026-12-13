#!/usr/bin/env bash
# M3b: LiDAR comparison on the KITTI tracking training split (CPU only).
#   1. lift_eval on the 10 training sequences with zero centre offset: the median along-ray
#      bias gives the cluster -> centre offset, the robust error spread gives the LiDAR
#      measurement noise (per class). Nothing is tuned on the validation sequences.
#   2. lift_eval on the 11 validation sequences with those parameters: BEV position error of
#      camera lifting vs LiDAR at 64 / 32 / 16 beams vs late fusion (results/kitti/lift_val.json).
#   3. TrackEval HOTA/MOTA/IDF1 for the LiDAR tracker variants with oracle boxes (clean and
#      noisy) and, if the detector run left them, with the TensorRT FP16 detections.
# Needs $KITTI_ROOT/training/velodyne/<seq>/<frame>.bin.
# Usage: scripts/kitti_lidar.sh    (run from the repository root)
set -euo pipefail
source scripts/env_greatlakes.sh
PY="$RT3D_PY"
THREADS="${SLURM_CPUS_PER_TASK:-4}"
export KITTI_ROOT="${KITTI_ROOT:-/scratch/cse584f26_class_root/cse584f26_class/fsyang/kitti/tracking}"
LOCAL="${TMPDIR:-/tmp}/rt3d_lidar_${SLURM_JOB_ID:-local}"
mkdir -p "$LOCAL" results/kitti
TRAIN_DIR="$KITTI_ROOT/training"
# Refuse partial downloads (one scan per image), unless the downloader marked the copy complete
# ($KITTI_ROOT/../VELODYNE_READY): then a few missing scans are only reported (lift_eval and
# track_dets count them and fall back to the camera).
READY="$KITTI_ROOT/../VELODYNE_READY"
for d in "$TRAIN_DIR"/image_02/*/; do
  s="$(basename "$d")"
  ni=$(ls "$d" | wc -l); nv=$(ls "$TRAIN_DIR/velodyne/$s" 2>/dev/null | wc -l)
  if [ "$ni" != "$nv" ]; then
    echo "velodyne/$s has $nv scans for $ni images"
    [ -e "$READY" ] || { echo "no $READY: download incomplete"; exit 1; }
  fi
done

cmake -S . -B build-lidar -DCMAKE_BUILD_TYPE=Release -DRT3D_BUILD_TESTS=OFF >/dev/null
cmake --build build-lidar -j "$THREADS" --target lift_eval track_dets 2>&1 | grep -E "error" || true

seqs() { "$PY" -c "from rt3d.kitti import TRACKING_${1}_SEQS as s; print(','.join(s))"; }
./build-lidar/lift_eval --kitti-root "$KITTI_ROOT" --seqs "$(seqs TRAIN)" \
  --lidar-offset-car 0 --lidar-offset-ped 0 --out results/kitti/lift_train_uncalibrated.json

# Calibrated LiDAR parameters from the training split (offset = -median along-ray bias).
read -r -a LIDAR_FLAGS < <("$PY" - <<'EOF'
import json
m = json.load(open("results/kitti/lift_train_uncalibrated.json"))["methods"]["lidar_64"]
out = []
for cls, flag in (("car", "car"), ("pedestrian", "ped")):
    r = m[cls]
    out += [f"--lidar-offset-{flag}", f"{max(0.0, -r['along_bias_m']):.3f}",
            f"--lidar-std-{flag}", f"{max(0.1, r['along_std_m']):.3f},{max(0.1, r['across_std_m']):.3f}"]
print(" ".join(out))
EOF
)
echo "LiDAR parameters from the training split: ${LIDAR_FLAGS[*]}" | tee results/kitti/lidar_params.txt

./build-lidar/lift_eval --kitti-root "$KITTI_ROOT" --seqs "$(seqs TRAIN)" "${LIDAR_FLAGS[@]}" \
  --out results/kitti/lift_train.json
./build-lidar/lift_eval --kitti-root "$KITTI_ROOT" --seqs "$(seqs VAL)" "${LIDAR_FLAGS[@]}" \
  --out results/kitti/lift_val.json

VARIANTS=cv_lift_height_prior,lidar
for o in clean noisy; do
  extra="${LIDAR_FLAGS[*]}"
  [ "$o" = noisy ] && extra="$extra --oracle-noise 2 --oracle-drop 0.1 --seed 1"
  "$PY" -m rt3d.kitti_track_eval --dets oracle --name "oracle_${o}_lidar" --variants "$VARIANTS" \
    --extra "$extra" --track-bin build-lidar/track_dets --work "$LOCAL" \
    --out "results/kitti/oracle_${o}_lidar.json"
done
DETS=results/raw/kitti_dets/trt_fp16
if [ -d "$DETS" ]; then
  "$PY" -m rt3d.kitti_track_eval --dets "$DETS" --name trt_fp16_lidar --variants "cv,ctrv,$VARIANTS" \
    --extra "${LIDAR_FLAGS[*]}" --track-bin build-lidar/track_dets --work "$LOCAL" \
    --out results/kitti/track_trt_fp16_lidar.json
else
  echo "no $DETS (run slurm/kitti_eval.sbatch first): skipping detector-based LiDAR tracking"
fi
"$PY" scripts/render_tables.py
rm -rf "$LOCAL"
