#!/bin/bash
#SBATCH --job-name=rt3d-tune
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --output=results/logs/%x-%j.log
# CPU: leave-one-sequence-out tracker tuning with the TensorRT FP16 detections (camera height-
# prior lifting). Stage 1 association grid; stage 2 filter grid with stage 1's majority choice.
#   sbatch -A <account> slurm/improve_tune.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source scripts/env_greatlakes.sh
export PYTHONPATH=src KITTI_ROOT=/scratch/cse584f26_class_root/cse584f26_class/$USER/kitti/tracking
DETS=results/raw/kitti_dets/trt_fp16
"$RT3D_PY" scripts/tune_tracker.py --grid assoc --dets $DETS --base "--lift height" \
  --out results/improve/tune_assoc.json
FIXED="$("$RT3D_PY" -c "import json; print(' '.join(json.load(open('results/improve/tune_assoc.json'))['most_chosen']['flags']))")"
echo "stage 1 majority choice: $FIXED"
"$RT3D_PY" scripts/tune_tracker.py --grid filter --dets $DETS --base "--lift height" --fixed "$FIXED" \
  --out results/improve/tune_filter.json
