#!/bin/bash
#SBATCH --job-name=rt3d-overlap
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=results/logs/%x-%j.log
# CPU: are KITTI 2015 stereo training frames inside the KITTI tracking sequences?
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source scripts/env_greatlakes.sh
export PYTHONPATH=src KITTI_ROOT=/scratch/cse584f26_class_root/cse584f26_class/$USER/kitti/tracking
K=/scratch/cse584f26_class_root/cse584f26_class/$USER/kitti
"$RT3D_PY" scripts/check_kitti15_overlap.py --kitti15 $K/sceneflow_dl/ex \
  --mapping $K/devkits_dl/sf/devkit/mapping/train_mapping.txt --out results/improve/kitti15_overlap.json
