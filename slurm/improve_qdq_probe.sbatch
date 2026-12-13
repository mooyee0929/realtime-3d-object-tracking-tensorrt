#!/bin/bash
#SBATCH --job-name=rt3d-qdq-probe
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=results/logs/%x-%j.log
# Which Q/DQ graph layout does TensorRT 8.6 build? Quantizes with 8 calibration frames (graph
# structure only; scales come from the full run) and tries an engine build for each layout.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export RT3D_GPU=1
source scripts/env_greatlakes.sh
export PYTHONPATH=src
GPU="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr -cs 'A-Za-z0-9' '_' | sed 's/_$//' | tr 'A-Z' 'a-z')"
BIN=build-improve-gpu-$GPU
P="${TMPDIR:-/tmp}/qdq_probe_$SLURM_JOB_ID"; mkdir -p "$P"
OUT=results/improve/deploy/qdq_probe_$GPU.txt; : > "$OUT"
for r in trt ort; do
  for q in conv:Conv convmm:Conv,MatMul; do
    n=${q%%:*}; ops=${q#*:}
    "$RT3D_PY" -m rt3d.quantize_qdq --onnx engines/rtdetr_r18vd_kitti.onnx --out "$P/${r}_$n.onnx" \
      --ops "$ops" --calib-list results/raw/kitti_lists/calib.txt --calib-count 8 --recipe $r \
      2>&1 | grep -E "^\{|Error" | cut -c1-200 || true
    if "$BIN/build_engine" --onnx "$P/${r}_$n.onnx" --engine "$P/${r}_$n.engine" --precision int8-qdq \
        > "$P/${r}_$n.log" 2>&1; then echo "$r $n: built" | tee -a "$OUT"
    else echo "$r $n: FAILED $(grep -E 'Error|error' "$P/${r}_$n.log" | tail -1 | cut -c1-200)" | tee -a "$OUT"; fi
  done
done
