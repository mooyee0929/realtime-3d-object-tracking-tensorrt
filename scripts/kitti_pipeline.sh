#!/usr/bin/env bash
# KITTI tracking pipeline (M1 + M3 on real data), AB3DMOT split: fine-tune on the 10 training
# sequences, evaluate on the 11 validation sequences.
#   stage "train": fine-tune RT-DETR R18 (PyTorch, AMP) -> $RUN/best.pt
#   stage "eval" : ONNX 1280x384 -> TensorRT FP32/FP16/INT8, detections on the validation
#                  sequences (PyTorch reference + C++ TensorRT pipeline), detection AP,
#                  TrackEval HOTA/MOTA/IDF1 for the tracker variants, latency.
# Usage: scripts/kitti_pipeline.sh train|eval     (run from the repository root)
set -euo pipefail
STAGE="${1:?train or eval}"
export RT3D_GPU=1
source scripts/env_greatlakes.sh
PY="$RT3D_PY"
THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS"
export KITTI_ROOT="${KITTI_ROOT:-/scratch/cse584f26_class_root/cse584f26_class/fsyang/kitti/tracking}"
WORK="${RT3D_WORK:-/scratch/cse595f26_class_root/cse595f26_class/fsyang/rt3d}"
RUN="${RUN:-$WORK/runs/kitti_trk_r18}"
STEPS="${STEPS:-6000}"
PRECISIONS="${PRECISIONS:-fp32 fp16 int8}"   # smoke runs: PRECISIONS=fp32 ORACLE=0
ORACLE="${ORACLE:-1}"
LOCAL="${TMPDIR:-/tmp}/rt3d_${SLURM_JOB_ID:-local}"
mkdir -p "$LOCAL" results/kitti results/latency engines
TRAIN_DIR="$KITTI_ROOT/training"

if [ "$STAGE" = train ]; then
  "$PY" -m rt3d.finetune --dataset tracking --out "$RUN" --steps "$STEPS" --batch 8 \
    --input-size 1280 384 --eval-every 1500 --val-stride 10 --workers "$((THREADS - 1))" --amp
  cp "$RUN/metrics.jsonl" results/kitti/finetune_metrics.jsonl
  cp "$RUN/config.json" results/kitti/finetune_config.json
  exit 0
fi

GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
TAG="kitti_$(echo "$GPU_NAME" | tr -cs 'A-Za-z0-9' '_' | sed 's/_$//' | tr 'A-Z' 'a-z')"
LISTS=results/raw/kitti_lists
"$PY" -m rt3d.kitti_frames --seqs val --image-root "$KITTI_ROOT" --out-dir "$LISTS/val" --single "$LISTS/val_all.txt"
"$PY" -m rt3d.kitti_frames --seqs train --stride 14 --image-root "$KITTI_ROOT" --single "$LISTS/calib.txt"

cmake -S . -B build-kitti -DCMAKE_BUILD_TYPE=Release -DRT3D_WITH_TRT=ON -DRT3D_WITH_ORT=ON \
  -DORT_LIB="$ORT_LIB" -DRT3D_BUILD_TESTS=OFF >/dev/null
cmake --build build-kitti -j "$THREADS" 2>&1 | grep -E "error" || true

ONNX=engines/rtdetr_r18vd_kitti.onnx
"$PY" -m rt3d.export_onnx --num-labels 3 --weights "$RUN/best.pt" --input-size 1280 384 --out "$ONNX"

DETS=results/raw/kitti_dets
"$PY" -m rt3d.kitti_dets --weights "$RUN/best.pt" --lists "$LISTS/val" --out-dir "$DETS/torch_fp32" | tail -2
"$PY" -m rt3d.kitti_det_eval --dets "$DETS/torch_fp32" --name pytorch_fp32 --out results/kitti/det_torch_fp32.json

for p in $PRECISIONS; do
  eng="engines/rtdetr_r18vd_kitti_${TAG}_${p}.engine"
  [ -f "$eng" ] || ./build-kitti/build_engine --onnx "$ONNX" --engine "$eng" --precision "$p" \
    --calib-list "$LISTS/calib.txt" --calib-cache "engines/rtdetr_r18vd_kitti_${TAG}_int8.calib" 2>&1 | tail -2
  ./build-kitti/bench_detector --backend trt --model "$eng" --list "$LISTS/val_all.txt" --max-images 200 \
    --warmup 100 --iters 1000 --label "${GPU_NAME} / TensorRT 8.6 ${p^^} (KITTI 1280x384)" \
    --json "results/latency/trt_${TAG}_${p}.json" > /dev/null
  mkdir -p "$DETS/trt_$p" "$LOCAL/trk_$p"
  : > "results/kitti/track_run_trt_${p}.log"
  for lst in "$LISTS"/val/*.txt; do
    s="$(basename "$lst" .txt)"
    ./build-kitti/track run --image-list "$lst" --calib "$TRAIN_DIR/calib/$s.txt" --oxts "$TRAIN_DIR/oxts/$s.txt" \
      --backend trt --model "$eng" --label-map kitti --dets-out "$DETS/trt_$p/$s.txt" \
      --kitti-out "$LOCAL/trk_$p/$s.txt" 2>&1 | tail -1 | sed "s/^/$s /" >> "results/kitti/track_run_trt_${p}.log"
  done
  "$PY" -m rt3d.kitti_det_eval --dets "$DETS/trt_$p" --name "tensorrt_$p" --out "results/kitti/det_trt_$p.json"
done

for d in torch_fp32 trt_fp16; do
  [ -d "$DETS/$d" ] || continue
  "$PY" -m rt3d.kitti_track_eval --dets "$DETS/$d" --name "$d" --work "$LOCAL" --out "results/kitti/track_$d.json" --track-bin build-kitti/track_dets
done
for d in trt_fp32 trt_int8; do
  [ -d "$DETS/$d" ] || continue
  "$PY" -m rt3d.kitti_track_eval --dets "$DETS/$d" --name "$d" --variants cv,ctrv,cv_lift_height_prior \
    --work "$LOCAL" --out "results/kitti/track_$d.json" --track-bin build-kitti/track_dets
done
for o in clean noisy; do
  [ "$ORACLE" = 1 ] || break
  extra=""; [ "$o" = noisy ] && extra="--oracle-noise 2 --oracle-drop 0.1 --seed 1"
  "$PY" -m rt3d.kitti_track_eval --dets oracle --name "oracle_$o" --extra "$extra" --work "$LOCAL" \
    --out "results/kitti/oracle_$o.json" --track-bin build-kitti/track_dets
done
"$PY" scripts/render_tables.py
rm -rf "$LOCAL"
