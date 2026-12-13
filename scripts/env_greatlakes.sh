# Environment for U-M Great Lakes (sourced by the pipeline scripts). Elsewhere, provide the
# same tools (CMake >= 3.22, GCC 11, Eigen 3.4, CUDA 11.8 + TensorRT 8.6 for the GPU backend)
# and a Python environment with `pip install -e .[dev]`.
if command -v module >/dev/null 2>&1; then
  module load gcc/11.2.0 cmake eigen/3.4.0 ffmpeg/6.0.0 >/dev/null 2>&1
  if [ "${RT3D_GPU:-0}" = 1 ]; then
    module load cuda/11.8.0 tensorrt/11.8-v8.6.1 >/dev/null 2>&1
    # The TensorRT module prepends its Python 3.10 site-packages (with an incompatible `onnx`)
    # to PYTHONPATH; only the C++ library is used here, so drop those entries.
    PYTHONPATH="$(echo "${PYTHONPATH:-}" | tr ':' '\n' | { grep -v '/tensorrt/' || true; } | paste -sd: -)"
    export PYTHONPATH
  fi
fi
export RT3D_PY="${RT3D_PY:-$HOME/venvs/cv/bin/python}"
export ORT_LIB="${ORT_LIB:-$("$RT3D_PY" -c 'import onnxruntime, glob, os; print(glob.glob(os.path.join(os.path.dirname(onnxruntime.__file__), "capi", "libonnxruntime.so*"))[0])')}"
