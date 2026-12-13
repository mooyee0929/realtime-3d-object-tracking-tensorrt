#!/usr/bin/env bash
# CPU half of `make bench`: build + all tests, ONNX export, PyTorch reference outputs, C++ ONNX
# Runtime (CPU EP) accuracy and latency, tracking simulation. Run from the repository root.
set -euo pipefail
source scripts/env_greatlakes.sh
PY="$RT3D_PY"
THREADS="${SLURM_CPUS_PER_TASK:-4}"
N_EVAL="${N_EVAL:-500}"
mkdir -p engines results/raw results/latency results/coco results/parity results/logs

cmake -S . -B build-cpu -DCMAKE_BUILD_TYPE=Release -DRT3D_WITH_ORT=ON -DORT_LIB="$ORT_LIB" >/dev/null
cmake --build build-cpu -j "$THREADS"
(cd build-cpu && ctest --output-on-failure -j "$THREADS" | tail -3)
"$PY" -m pytest -q tests | tail -3

"$PY" -m rt3d.export_onnx --out engines/rtdetr_r18vd.onnx

for b in torch torch-hfpre; do
  d=results/raw/${b//-/_}_fp32
  mkdir -p "$d"
  "$PY" -m rt3d.run_backend --backend "$b" --dump-dir "$d" --max-images "$N_EVAL"
  "$PY" -m rt3d.coco_eval --dump-dir "$d" --name "pytorch_${b}_fp32" --max-images "$N_EVAL" \
    --out "results/coco/${b//-/_}_fp32.json"
done

mkdir -p results/raw/ort_cpu_cpp
./build-cpu/bench_detector --backend onnx --model engines/rtdetr_r18vd.onnx \
  --list data/coco/eval_files.txt --image-dir data/coco/val2017 --max-images "$N_EVAL" \
  --dump-dir results/raw/ort_cpu_cpp --threads "$THREADS" --warmup 10 --iters 100 \
  --label "CPU ($(lscpu | sed -n 's/^Model name: *//p' | head -1), ${THREADS} threads) / ONNX Runtime C++" \
  --json results/latency/ort_cpu_cpp.json
"$PY" -m rt3d.coco_eval --dump-dir results/raw/ort_cpu_cpp --name onnxruntime_cpu_cpp \
  --max-images "$N_EVAL" --out results/coco/ort_cpu_cpp.json
"$PY" -m rt3d.parity --ref results/raw/torch_fp32 --other results/raw/ort_cpu_cpp \
  --name onnxruntime_cpu_cpp --max-images "$N_EVAL" --out results/parity/ort_cpu_cpp.json

./build-cpu/sim_eval --seeds 5 --frames 300 --out results/tracking_sim.json
"$PY" scripts/render_tables.py
