#!/bin/bash
#SBATCH --job-name=rt3d-depth-cpu
#SBATCH --partition=standard
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=results/logs/%x-%j.log
# Improvements, step 1 (CPU): extract the right colour images (training split only) and compute
# OpenCV StereoSGBM depth for all 21 tracking training sequences.
#   sbatch -A <account> slurm/improve_depth_cpu.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source scripts/env_greatlakes.sh
K=/scratch/cse584f26_class_root/cse584f26_class/$USER/kitti
export KITTI_ROOT=$K/tracking
if [ ! -e "$K/IMAGE_03_READY" ]; then
  unzip -q -n "$K/zips/data_tracking_image_3.zip" 'training/image_03/*' -d "$KITTI_ROOT"
  n2=$(find "$KITTI_ROOT/training/image_02" -name '*.png' | wc -l)
  n3=$(find "$KITTI_ROOT/training/image_03" -name '*.png' | wc -l)
  echo "image_02 $n2, image_03 $n3"
  [ "$n2" = "$n3" ] && touch "$K/IMAGE_03_READY"
fi
OUT=/scratch/cse584f26_class_root/cse584f26_class/$USER/rt3d_improve/depth/sgbm
PYTHONPATH=src "$RT3D_PY" -m rt3d.depth_maps --method sgbm --out "$OUT" --workers "$SLURM_CPUS_PER_TASK"
