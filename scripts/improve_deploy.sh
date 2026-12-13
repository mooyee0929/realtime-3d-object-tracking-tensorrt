#!/usr/bin/env bash
# Deployment improvements on one GPU (run on a GPU node, from the repository root):
#   1. explicit INT8: Q/DQ ONNX models (rt3d.quantize_qdq; Conv only, and Conv + MatMul),
#      engines built with --precision int8-qdq, per-layer precision and GPU time from trtexec;
#   2. latency of every engine with the host path (C++ resize, float upload), the device path
#      (uint8 upload + CUDA resize) and the device path replayed as a CUDA graph, 3 repeats;
#      concurrent engine contexts (1 / 2 / 3 workers) for throughput;
#   3. parity of the device path against the host path (raw outputs), and KITTI detection AP /
#      TrackEval HOTA of the variants that change numerics.
# Usage: scripts/improve_deploy.sh
set -euo pipefail
echo "improve_deploy on $(hostname) at $(date -Is)"
export RT3D_GPU=1
source scripts/env_greatlakes.sh
PY="$RT3D_PY"
export PYTHONPATH=src
THREADS="${SLURM_CPUS_PER_TASK:-4}"
export KITTI_ROOT="${KITTI_ROOT:-/scratch/cse584f26_class_root/cse584f26_class/$USER/kitti/tracking}"
TRAIN_DIR="$KITTI_ROOT/training"
GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
TAG="$(echo "$GPU_NAME" | tr -cs 'A-Za-z0-9' '_' | sed 's/_$//' | tr 'A-Z' 'a-z')"
OUT=results/improve/deploy/$TAG
LOCAL="${TMPDIR:-/tmp}/rt3d_deploy_${SLURM_JOB_ID:-local}"
mkdir -p "$OUT" "$LOCAL"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > "$OUT/gpu.csv"
BIN=build-improve-gpu-$TAG
cmake -S . -B "$BIN" -DCMAKE_BUILD_TYPE=Release -DRT3D_WITH_TRT=ON -DRT3D_BUILD_TESTS=OFF >/dev/null
cmake --build "$BIN" -j "$THREADS" 2>&1 | grep -E " error" || true
LISTS=results/raw/kitti_lists
ONNX=engines/rtdetr_r18vd_kitti.onnx
E=engines/rtdetr_r18vd_kitti_kitti_${TAG}

# 1. Engines.
for q in conv:Conv convmm:Conv,MatMul; do
  n=${q%%:*}; ops=${q#*:}
  [ -f "engines/rtdetr_r18vd_kitti_qdq_$n.onnx" ] || "$PY" -m rt3d.quantize_qdq --onnx "$ONNX" \
    --out "engines/rtdetr_r18vd_kitti_qdq_$n.onnx" --ops "$ops" --calib-list "$LISTS/calib.txt" \
    || echo "quantization $n failed"
  cp "engines/rtdetr_r18vd_kitti_qdq_$n.json" "$OUT/qdq_$n.json" 2>/dev/null || true
done
for p in fp32 fp16 int8; do
  [ -f "${E}_$p.engine" ] || "$BIN/build_engine" --onnx "$ONNX" --engine "${E}_$p.engine" --precision "$p" \
    --calib-list "$LISTS/calib.txt" --calib-cache "${E}_int8.calib" 2>&1 | tail -1
done
for n in conv convmm; do
  [ -f "${E}_qdq_$n.engine" ] || { "$BIN/build_engine" --onnx "engines/rtdetr_r18vd_kitti_qdq_$n.onnx" \
    --engine "${E}_qdq_$n.engine" --precision int8-qdq > "$OUT/build_qdq_$n.log" 2>&1 \
    || echo "engine qdq_$n failed (see $OUT/build_qdq_$n.log)"; }
done
PRECS=""
for p in fp32 fp16 int8 qdq_conv qdq_convmm; do [ -f "${E}_$p.engine" ] && PRECS="$PRECS $p"; done
echo "engines:$PRECS"
# Per-layer precision and pure GPU time (trtexec rebuild with detailed verbosity, CUDA graph).
for p in $PRECS; do
  [ "$p" = fp32 ] && continue
  [ -s "$OUT/trtexec_$p.txt" ] && continue   # outputs that exist are kept (rerun = fill gaps)
  case $p in
    fp16) src=$ONNX; flags=(--fp16) ;;
    int8) src=$ONNX; flags=(--int8 --fp16 "--calib=${E}_int8.calib") ;;
    qdq_*) src=engines/rtdetr_r18vd_kitti_${p}.onnx; flags=(--int8 --fp16) ;;
  esac
  trtexec --onnx="$src" "${flags[@]}" --memPoolSize=workspace:4096 --profilingVerbosity=detailed \
    --exportLayerInfo="$OUT/layers_$p.json" --noDataTransfers --useCudaGraph --warmUp=500 --duration=10 \
    > "$LOCAL/trtexec_$p.log" 2>&1 || echo "trtexec $p failed"
  grep -E "GPU Compute Time: min" "$LOCAL/trtexec_$p.log" | tail -1 | tee "$OUT/trtexec_$p.txt" || true
done

# 2. Latency (200 KITTI frames held in memory, 100 warm-up + 1000 timed iterations).
BENCH=("$BIN/bench_detector" --backend trt --list "$LISTS/val_all.txt" --max-images 200 --warmup 100 --iters 1000)
# Nsight Systems timeline of the FP16 engine, host path vs CUDA-graph device path (summary
# tables kept; the .nsys-rep files stay on scratch).
if command -v nsys > /dev/null && [ ! -f "$OUT/nsys_fp16_graph_cudaapisum.csv" ]; then
  for mode in host graph; do
    case $mode in host) mf=() ;; graph) mf=(--cuda-graph) ;; esac
    rep="$LOCAL/nsys_fp16_$mode"
    nsys profile -t cuda,osrt -s none --force-overwrite true -o "$rep" \
      "$BIN/bench_detector" --backend trt --list "$LISTS/val_all.txt" --max-images 200 --warmup 50 \
      --iters 300 --model "${E}_fp16.engine" "${mf[@]}" --json "$LOCAL/nsys_$mode.json" > "$LOCAL/nsys_$mode.log" 2>&1 \
      || echo "nsys $mode failed"
    # Report names of Nsight Systems 2022.4 (CUDA 11.8); it exits 0 even on an unknown report.
    for r in gpukernsum gpumemtimesum cudaapisum; do
      nsys stats -q --report "$r" --format csv -o "$OUT/nsys_fp16_${mode}" "$rep.nsys-rep" > /dev/null 2>&1 || true
      [ -f "$OUT/nsys_fp16_${mode}_$r.csv" ] || echo "nsys stats $r failed"
    done
    mkdir -p "/scratch/cse584f26_class_root/cse584f26_class/$USER/rt3d_improve/nsys"
    cp "$rep.nsys-rep" "/scratch/cse584f26_class_root/cse584f26_class/$USER/rt3d_improve/nsys/${TAG}_fp16_$mode.nsys-rep" 2>/dev/null || true
  done
fi
for p in $PRECS; do
  for mode in host device graph; do
    case $mode in host) mf=() ;; device) mf=(--device-preprocess) ;; graph) mf=(--cuda-graph) ;; esac
    for r in 1 2 3; do
      [ -f "$OUT/lat_${p}_${mode}_r$r.json" ] && continue
      "${BENCH[@]}" --model "${E}_$p.engine" "${mf[@]}" --label "$GPU_NAME / TRT $p / $mode" \
        --json "$OUT/lat_${p}_${mode}_r$r.json" > /dev/null
    done
  done
done
for w in 1 2 3; do
  for mode in host graph; do
    case $mode in host) mf=() ;; graph) mf=(--cuda-graph) ;; esac
    [ -f "$OUT/conc_fp16_${mode}_w$w.json" ] && continue
    "${BENCH[@]}" --model "${E}_fp16.engine" "${mf[@]}" --throughput-workers "$w" --iters 2000 \
      --label "$GPU_NAME / TRT fp16 / $mode / $w workers" --json "$OUT/conc_fp16_${mode}_w$w.json" > /dev/null
  done
done

# 3. Parity of the device path, and accuracy of the variants that change numerics.
for mode in host graph; do
  [ -f "$OUT/parity_fp16_graph_vs_host.json" ] && continue
  case $mode in host) mf=() ;; graph) mf=(--cuda-graph) ;; esac
  mkdir -p "$LOCAL/dump_$mode"
  "${BENCH[@]}" --model "${E}_fp16.engine" "${mf[@]}" --iters 0 --max-images 200 --dump-dir "$LOCAL/dump_$mode" > /dev/null
done
[ -f "$OUT/parity_fp16_graph_vs_host.json" ] || "$PY" scripts/compare_dumps.py "$LOCAL/dump_host" "$LOCAL/dump_graph" --queries 300 --classes 3 \
  --out "$OUT/parity_fp16_graph_vs_host.json"
DETS=results/raw/kitti_dets
for pm in fp16:graph int8:graph qdq_conv:graph qdq_convmm:graph; do
  p=${pm%%:*}; mode=${pm#*:}
  [ -f "${E}_$p.engine" ] || continue
  [ -f "$OUT/track_${p}_$mode.json" ] && continue
  d="$DETS/improve_${TAG}_${p}_$mode"
  mkdir -p "$d" "$LOCAL/trk"
  for lst in "$LISTS"/val/*.txt; do
    s="$(basename "$lst" .txt)"
    "$BIN/track" run --image-list "$lst" --calib "$TRAIN_DIR/calib/$s.txt" --oxts "$TRAIN_DIR/oxts/$s.txt" \
      --backend trt --model "${E}_$p.engine" --label-map kitti --cuda-graph --dets-out "$d/$s.txt" \
      --kitti-out "$LOCAL/trk/$s.txt" > /dev/null 2>&1
  done
  "$PY" -m rt3d.kitti_det_eval --dets "$d" --name "tensorrt_${p}_$mode" --out "$OUT/det_${p}_$mode.json" | tail -1
  "$PY" -m rt3d.kitti_track_eval --dets "$d" --name "${TAG}_${p}_$mode" --variants cv,cv_lift_height_prior \
    --work "$LOCAL" --track-bin build-improve/track_dets --out "$OUT/track_${p}_$mode.json" | tail -2
done
rm -rf "$LOCAL"
