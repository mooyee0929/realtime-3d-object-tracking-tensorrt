#!/usr/bin/env bash
# Why is TensorRT FP16 not faster than FP32 for RT-DETR R18 at batch 1? (GPU job)
#   - rebuilds the COCO engines with trtexec at batch 1 / 4 / 8 (same flags as build_engine:
#     FP16 = kFP16, INT8 = kINT8 + kFP16 with the build_engine calibration cache, 4 GiB
#     workspace) with detailed profiling verbosity, and exports per-layer precision/tactics;
#   - times GPU compute with and without CUDA graphs (no host transfers);
#   - exports a per-layer profile at batch 1.
# scripts/trt_profile_summary.py turns the logs and JSON into results/trt_profile/summary.json.
# Usage: scripts/trt_profile.sh   (repository root, on a GPU node; engines/ from gpu_pipeline.sh)
set -euo pipefail
export RT3D_GPU=1
source scripts/env_greatlakes.sh
PY="$RT3D_PY"
GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
TAG="$(echo "$GPU_NAME" | tr -cs 'A-Za-z0-9' '_' | sed 's/_$//' | tr 'A-Z' 'a-z')"
OUT=results/trt_profile
LOCAL="${TMPDIR:-/tmp}/rt3d_prof_${SLURM_JOB_ID:-local}"
mkdir -p "$OUT" "$LOCAL"
CALIB="engines/rtdetr_r18vd_${TAG}_int8.calib"
[ -f "$CALIB" ] || { echo "missing $CALIB (run gpu_pipeline.sh first)"; exit 1; }

cp engines/rtdetr_r18vd.onnx "$LOCAL/b1.onnx"
for b in 4 8; do
  "$PY" -m rt3d.export_onnx --batch "$b" --out "$LOCAL/b$b.onnx" | tail -1
done

for b in 1 4 8; do
  for p in fp32 fp16 int8; do
    case $p in
      fp32) flags=() ;;
      fp16) flags=(--fp16) ;;
      int8) flags=(--int8 --fp16 "--calib=$CALIB") ;;
    esac
    eng="$LOCAL/b${b}_$p.engine"
    log="$OUT/trtexec_b${b}_${p}"
    trtexec --onnx="$LOCAL/b$b.onnx" "${flags[@]}" --memPoolSize=workspace:4096 \
      --profilingVerbosity=detailed --saveEngine="$eng" --exportLayerInfo="$OUT/layers_b${b}_$p.json" \
      --noDataTransfers --warmUp=500 --duration=10 > "$log.build.log" 2>&1
    trtexec --loadEngine="$eng" --noDataTransfers --useCudaGraph --warmUp=500 --duration=10 \
      > "$log.graph.log" 2>&1
    if [ "$b" = 1 ]; then
      trtexec --loadEngine="$eng" --noDataTransfers --warmUp=200 --iterations=500 --dumpProfile \
        --separateProfileRun --exportProfile="$OUT/profile_b1_$p.json" > "$log.profile.log" 2>&1
    fi
    grep -E "GPU Compute Time:|Throughput:" "$log.build.log" "$log.graph.log" | sed "s/^/b$b $p /"
  done
done
"$PY" scripts/trt_profile_summary.py --dir "$OUT" --gpu "$GPU_NAME"
gzip -f "$OUT"/*.log
rm -rf "$LOCAL"
