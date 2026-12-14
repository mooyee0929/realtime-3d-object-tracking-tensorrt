#!/bin/bash
#SBATCH --job-name=rt3d-lift2
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=results/logs/%x-%j.log
# CPU: lifting evaluation of the learned depth maps, SGBM track-only rerun (adds the 3-D track
# error), and the LiDAR reference rows with the same metric.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
D=/scratch/cse584f26_class_root/cse584f26_class/$USER/rt3d_improve/depth
for m in gm_sceneflow dav2_small gm_kitti15; do
  [ -f "$D/$m/0020.u16" ] && bash scripts/improve_lift.sh "$m" "$D/$m" || echo "skip $m"
done
bash scripts/improve_lift.sh sgbm "$D/sgbm" track
source scripts/env_greatlakes.sh
export PYTHONPATH=src KITTI_ROOT=/scratch/cse584f26_class_root/cse584f26_class/$USER/kitti/tracking
LIDAR="$(sed 's/^.*split: //' results/kitti/lidar_params.txt)"
"$RT3D_PY" -m rt3d.kitti_track_eval --dets results/raw/kitti_dets/trt_fp16 --name trt_fp16_lidar_ref \
  --variants cv_lift_height_prior,cv_fusion,cv_lidar_only --extra "$LIDAR" \
  --track-bin build-improve/track_dets --work "${TMPDIR:-/tmp}/rt3d_lidar_ref_$SLURM_JOB_ID" \
  --out results/improve/lift/lidar_ref_track_trt_fp16.json
