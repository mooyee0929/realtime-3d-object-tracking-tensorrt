#!/usr/bin/env bash
# Smoke run of the full C++ pipeline (reader -> TensorRT FP16 -> lifting -> tracking -> encoder)
# on a GPU node. COCO stills are not a video, so this checks plumbing and the MP4 encoder, not
# tracking. Rebuilds build-gpu/track if needed. Usage: scripts/track_smoke.sh
set -euo pipefail
export RT3D_GPU=1
source scripts/env_greatlakes.sh
GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
TAG="$(echo "$GPU_NAME" | tr -cs 'A-Za-z0-9' '_' | sed 's/_$//' | tr 'A-Z' 'a-z')"
cmake -S . -B build-gpu -DCMAKE_BUILD_TYPE=Release -DRT3D_WITH_TRT=ON -DRT3D_WITH_ORT=ON \
  -DORT_LIB="$ORT_LIB" -DRT3D_BUILD_TESTS=OFF >/dev/null
cmake --build build-gpu -j "${SLURM_CPUS_PER_TASK:-4}" --target track 2>&1 | grep -E "error" || true
out="results/raw/track_smoke_${TAG}.mp4"
./build-gpu/track run --images data/coco/val2017 --max-frames 60 --backend trt \
  --model "engines/rtdetr_r18vd_${TAG}_fp16.engine" --out "$out" \
  --kitti-out "results/raw/track_smoke_${TAG}_kitti.txt" 2>&1 | tail -3
ffprobe -v error -show_entries stream=width,height,nb_frames -of csv=p=0 "$out"
