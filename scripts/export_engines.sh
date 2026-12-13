#!/usr/bin/env bash
# PyTorch -> ONNX -> TensorRT engines (FP32, FP16, INT8 with entropy calibration).
#   scripts/export_engines.sh [model_dir] [weights.pt] [num_labels]
# Run on the machine that will execute the engines (TensorRT engines are GPU- and
# version-specific). Needs build-gpu/build_engine (cmake -DRT3D_WITH_TRT=ON).
set -euo pipefail
MODEL="${1:-data/models/rtdetr_r18vd}"
WEIGHTS="${2:-}"
LABELS="${3:-}"
PY="${RT3D_PY:-python}"
NAME="$(basename "$MODEL")${WEIGHTS:+_ft}"
mkdir -p engines
args=(--model "$MODEL" --out "engines/${NAME}.onnx")
[ -n "$WEIGHTS" ] && args+=(--weights "$WEIGHTS")
[ -n "$LABELS" ] && args+=(--num-labels "$LABELS")
"$PY" -m rt3d.export_onnx "${args[@]}"
for p in fp32 fp16 int8; do
  ./build-gpu/build_engine --onnx "engines/${NAME}.onnx" --engine "engines/${NAME}_${p}.engine" \
    --precision "$p" --calib-list "${CALIB_LIST:-data/coco/calib_files.txt}" \
    --calib-dir "${CALIB_DIR:-data/coco/val2017}" --calib-count "${N_CALIB:-300}" \
    --calib-cache "engines/${NAME}_int8.calib"
done
