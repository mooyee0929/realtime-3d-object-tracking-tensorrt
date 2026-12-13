#!/usr/bin/env bash
# GPU half of `make bench`: TensorRT engines (FP32 / FP16 / INT8 PTQ), C++ latency and raw
# outputs, ONNX Runtime CUDA EP and PyTorch eager baselines, accuracy and parity vs PyTorch.
# Needs the outputs of scripts/cpu_pipeline.sh (ONNX file, ONNX Runtime CPU dumps).
set -euo pipefail
export RT3D_GPU=1
source scripts/env_greatlakes.sh
PY="$RT3D_PY"
THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS"
N_EVAL="${N_EVAL:-500}"
N_CALIB="${N_CALIB:-300}"
GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
TAG="${GPU_TAG:-$(echo "$GPU_NAME" | tr -cs 'A-Za-z0-9' '_' | sed 's/_$//' | tr 'A-Z' 'a-z')}"
mkdir -p engines results/raw results/latency results/coco results/parity
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > "results/latency/${TAG}_gpu.csv"

# PyTorch FP32 reference outputs (on the GPU; TF32 is disabled in rt3d.run_backend), plus the
# Hugging Face preprocessing variant, and the parity of the CPU job's ONNX Runtime C++ run.
for b in torch torch-hfpre; do
  d=results/raw/${b//-/_}_fp32
  mkdir -p "$d"
  "$PY" -m rt3d.run_backend --backend "$b" --dump-dir "$d" --max-images "$N_EVAL"
  "$PY" -m rt3d.coco_eval --dump-dir "$d" --name "pytorch_${b}_fp32" --max-images "$N_EVAL" \
    --out "results/coco/${b//-/_}_fp32.json"
done
# Parity runs on lossless PNG copies (identical pixels for Python and C++ decoders).
PNG=(--list data/coco/parity_files.txt --image-dir data/coco/val2017_png)
mkdir -p results/raw/png/torch_fp32
"$PY" -m rt3d.run_backend --backend torch --dump-dir results/raw/png/torch_fp32 "${PNG[@]}"
parity() {  # parity <name> <dump dir> <out stem>
  "$PY" -m rt3d.parity --ref results/raw/png/torch_fp32 --other "$2" --name "$1" "${PNG[@]}" \
    --out "results/parity/$3.json"
}
[ -d results/raw/png/ort_cpu_cpp ] && parity onnxruntime_cpu_cpp results/raw/png/ort_cpu_cpp ort_cpu_cpp

cmake -S . -B build-gpu -DCMAKE_BUILD_TYPE=Release -DRT3D_WITH_TRT=ON -DRT3D_WITH_ORT=ON \
  -DORT_LIB="$ORT_LIB" -DRT3D_BUILD_TESTS=OFF >/dev/null
cmake --build build-gpu -j "$THREADS"

for p in fp32 fp16 int8; do
  eng="engines/rtdetr_r18vd_${TAG}_${p}.engine"
  if [ ! -f "$eng" ]; then
    ./build-gpu/build_engine --onnx engines/rtdetr_r18vd.onnx --engine "$eng" --precision "$p" \
      --calib-list data/coco/calib_files.txt --calib-dir data/coco/val2017 \
      --calib-count "$N_CALIB" --calib-cache "engines/rtdetr_r18vd_${TAG}_int8.calib" \
      2>&1 | tail -5
  fi
  d="results/raw/trt_${TAG}_${p}"
  mkdir -p "$d"
  ./build-gpu/bench_detector --backend trt --model "$eng" --list data/coco/eval_files.txt \
    --image-dir data/coco/val2017 --max-images "$N_EVAL" --dump-dir "$d" --warmup 100 --iters 1000 \
    --label "${GPU_NAME} / TensorRT 8.6 ${p^^}" --json "results/latency/trt_${TAG}_${p}.json"
  "$PY" -m rt3d.coco_eval --dump-dir "$d" --name "tensorrt_${p}" --max-images "$N_EVAL" \
    --out "results/coco/trt_${TAG}_${p}.json"
  mkdir -p "results/raw/png/trt_${TAG}_${p}"
  ./build-gpu/bench_detector --backend trt --model "$eng" "${PNG[@]}" \
    --dump-dir "results/raw/png/trt_${TAG}_${p}" --iters 0
  parity "tensorrt_${p}" "results/raw/png/trt_${TAG}_${p}" "trt_${TAG}_${p}"
done

# Python baselines on the same GPU: PyTorch eager FP32/FP16 and ONNX Runtime CUDA EP latency.
"$PY" scripts/bench_python_gpu.py --onnx engines/rtdetr_r18vd.onnx --gpu-name "$GPU_NAME" \
  --tag "${TAG}" || echo "python GPU baselines failed (non-fatal)"
d="results/raw/ort_cuda_${TAG}"
mkdir -p "$d"
if "$PY" -m rt3d.run_backend --backend ort-cuda --onnx engines/rtdetr_r18vd.onnx --dump-dir "$d" \
    --max-images "$N_EVAL"; then
  "$PY" -m rt3d.coco_eval --dump-dir "$d" --name onnxruntime_cuda --max-images "$N_EVAL" \
    --out "results/coco/ort_cuda_${TAG}.json"
  mkdir -p "results/raw/png/ort_cuda_${TAG}"
  "$PY" -m rt3d.run_backend --backend ort-cuda --onnx engines/rtdetr_r18vd.onnx \
    --dump-dir "results/raw/png/ort_cuda_${TAG}" "${PNG[@]}"
  parity onnxruntime_cuda "results/raw/png/ort_cuda_${TAG}" "ort_cuda_${TAG}"
fi
# Smoke run of the full C++ pipeline (reader -> TensorRT FP16 -> lifting -> tracking -> encoder).
# COCO stills are not a video, so this checks plumbing and per-frame latency, not tracking.
./build-gpu/track run --images data/coco/val2017 --max-frames 60 --backend trt \
  --model "engines/rtdetr_r18vd_${TAG}_fp16.engine" --out "results/raw/track_smoke_${TAG}.mp4" \
  --kitti-out "results/raw/track_smoke_${TAG}_kitti.txt" 2>&1 | tail -3 || echo "track smoke run failed"
"$PY" scripts/render_tables.py
