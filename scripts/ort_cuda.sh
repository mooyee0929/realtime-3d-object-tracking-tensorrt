#!/usr/bin/env bash
# ONNX Runtime CUDA EP row of the deployment table (GPU node): accuracy dumps, parity dumps and
# latency. The project venv's onnxruntime-gpu 1.32 is built for CUDA 13, which no longer
# supports Volta (sm_70) GPUs such as the V100, so this uses a separate small venv with
# onnxruntime-gpu 1.20.2 (CUDA 12.x + cuDNN 9) and the CUDA 12 libraries that torch cu126
# already ships in the project venv:
#   python3.12 -m venv ~/venvs/ort-cu12
#   ~/venvs/ort-cu12/bin/pip install onnxruntime-gpu==1.20.2 numpy pillow
# Usage: scripts/ort_cuda.sh   (repository root)
set -euo pipefail
source scripts/env_greatlakes.sh
PY="$RT3D_PY"
ORT_PY="${ORT_CUDA_PY:-$HOME/venvs/ort-cu12/bin/python}"
[ -x "$ORT_PY" ] || { echo "no $ORT_PY: see the header of this script"; exit 1; }
NV="$("$PY" -c 'import nvidia, os; print(os.path.dirname(nvidia.__path__[0]))')/nvidia"
LIBS="$NV/cuda_runtime/lib:$NV/cublas/lib:$NV/cudnn/lib:$NV/cufft/lib:$NV/curand/lib:$NV/cuda_nvrtc/lib"
ort() { LD_LIBRARY_PATH="$LIBS:${LD_LIBRARY_PATH:-}" PYTHONPATH=src "$ORT_PY" "$@"; }
GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
TAG="$(echo "$GPU_NAME" | tr -cs 'A-Za-z0-9' '_' | sed 's/_$//' | tr 'A-Z' 'a-z')"
N_EVAL="${N_EVAL:-500}"
PNG=(--list data/coco/parity_files.txt --image-dir data/coco/val2017_png)

d="results/raw/ort_cuda_${TAG}"
mkdir -p "$d" "results/raw/png/ort_cuda_${TAG}"
ort -m rt3d.run_backend --backend ort-cuda --onnx engines/rtdetr_r18vd.onnx --dump-dir "$d" \
  --max-images "$N_EVAL"
"$PY" -m rt3d.coco_eval --dump-dir "$d" --name onnxruntime_cuda --max-images "$N_EVAL" \
  --out "results/coco/ort_cuda_${TAG}.json"
ort -m rt3d.run_backend --backend ort-cuda --onnx engines/rtdetr_r18vd.onnx \
  --dump-dir "results/raw/png/ort_cuda_${TAG}" "${PNG[@]}"
"$PY" -m rt3d.parity --ref results/raw/png/torch_fp32 --other "results/raw/png/ort_cuda_${TAG}" \
  --name onnxruntime_cuda "${PNG[@]}" --out "results/parity/ort_cuda_${TAG}.json"
ort scripts/bench_python_gpu.py --skip-torch --onnx engines/rtdetr_r18vd.onnx --gpu-name "$GPU_NAME" \
  --tag "$TAG"
