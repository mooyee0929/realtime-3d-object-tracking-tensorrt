#!/bin/bash
#SBATCH --job-name=rt3d-kitti-lidar
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=results/logs/%x-%j.log
# M3b LiDAR comparison (CPU). Needs the Velodyne scans; run after kitti_eval for the detector rows:
#   sbatch -A "$SLURM_ACCOUNT" --dependency=afterok:<eval job> slurm/kitti_lidar.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
S="${TMPDIR:-/tmp}/kitti_lidar_${SLURM_JOB_ID}.sh"; cp scripts/kitti_lidar.sh "$S"  # private copy: edits cannot break a running job
bash "$S"
