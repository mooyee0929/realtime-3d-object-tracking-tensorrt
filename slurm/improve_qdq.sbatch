#!/bin/bash
#SBATCH --job-name=rt3d-qdq
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=02:00:00
#SBATCH --output=results/logs/%x-%j.log
# CPU: explicit INT8 Q/DQ ONNX models (percentile calibration on 200 KITTI training frames),
# before the GPU deploy run builds engines from them.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source scripts/env_greatlakes.sh
export PYTHONPATH=src
for q in conv:Conv convmm:Conv,MatMul; do
  n=${q%%:*}; ops=${q#*:}
  /usr/bin/time -v "$RT3D_PY" -m rt3d.quantize_qdq --onnx engines/rtdetr_r18vd_kitti.onnx \
    --out "engines/rtdetr_r18vd_kitti_qdq_$n.onnx" --ops "$ops" \
    --calib-list results/raw/kitti_lists/calib.txt 2>&1 | grep -v pthread_setaffinity | \
    grep -E "^\{|Maximum resident|Elapsed|Error|error" || true
done
ls -la engines/rtdetr_r18vd_kitti_qdq_*.onnx
