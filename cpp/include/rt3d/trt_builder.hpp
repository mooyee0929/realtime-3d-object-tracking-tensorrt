// ONNX -> TensorRT engine, FP32 / FP16 / INT8 (post-training quantization with an entropy
// calibrator that feeds images through the same C++ preprocessing as inference).
#pragma once

#include <string>
#include <vector>

namespace rt3d {

struct EngineBuildOptions {
  std::string onnx_path;
  std::string engine_path;
  std::string precision = "fp16";  // fp32 | fp16 | int8 (int8 layers + fp16 fallback)
  std::vector<std::string> calib_images;
  std::string calib_cache;         // reused if present, written after calibration
  size_t workspace_mb = 4096;
  bool verbose = false;
};

// Returns the build time in seconds. Throws std::runtime_error on failure.
double build_engine(const EngineBuildOptions& opt);

}  // namespace rt3d
