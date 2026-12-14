// Backend-independent interface of the 2-D detector: CHW float input in [0, 1], RT-DETR raw
// outputs (logits [Q x C], boxes [Q x 4] normalized cxcywh). Pre/post-processing live outside
// the backend so every backend runs exactly the same C++ code around the network.
#pragma once

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "rt3d/image.hpp"

namespace rt3d {

struct InferTimes {
  double h2d_ms = 0, compute_ms = 0, d2h_ms = 0;  // backend-internal stages (GPU backends)
  double preprocess_ms = 0;                      // device preprocessing (infer_image only)
  double total_ms = 0;                           // wall time of infer()
};

// Options of the device-side fast path (TensorRT backend).
struct DeviceOptions {
  bool cuda_graph = false;  // replay H2D + preprocessing + network + D2H as one CUDA graph
};

class Detector {
 public:
  virtual ~Detector() = default;
  // input: 3 x input_h() x input_w() floats; logits/boxes sized num_queries()*num_classes() / *4.
  virtual void infer(const float* input, float* logits, float* boxes, InferTimes* times) = 0;
  virtual std::string name() const = 0;
  // Bytes of device memory the backend allocated (engine weights, activations, I/O); -1 if
  // not applicable (CPU backends).
  virtual double device_memory_mb() const { return -1.0; }
  // Fast path: takes the decoded image and runs the preprocessing on the device (uploads
  // uint8 HWC instead of the float CHW tensor). Same outputs as preprocess_bilinear_chw +
  // infer() up to float rounding. Backends without it throw.
  virtual bool has_device_preprocess() const { return false; }
  virtual void infer_image(const ImageU8& img, float* logits, float* boxes, InferTimes* times) {
    (void)img, (void)logits, (void)boxes, (void)times;
    throw std::runtime_error(name() + " has no device preprocessing");
  }
  virtual void set_device_options(const DeviceOptions&) {}
  int input_w() const { return in_w_; }
  int input_h() const { return in_h_; }
  int num_queries() const { return queries_; }
  int num_classes() const { return classes_; }

 protected:
  int in_w_ = 640, in_h_ = 640, queries_ = 300, classes_ = 80;
};

// ONNX Runtime session options.
struct OrtOptions {
  int threads = 0;          // intra-op threads of the CPU EP (0: ORT default)
  std::string ep = "cpu";   // execution provider: cpu | coreml (Apple; needs an ORT build with it)
  // CoreML EP: model format (MLProgram | NeuralNetwork) and compute units
  // (ALL | CPUOnly | CPUAndGPU | CPUAndNeuralEngine).
  std::string coreml_format = "MLProgram";
  std::string coreml_units = "ALL";
  // Fail at session creation if any node would fall back to the CPU EP (parity tests use this
  // to make sure the requested EP really runs the whole graph).
  bool no_cpu_fallback = false;
};

// Factories; each throws std::runtime_error when the backend was not compiled in.
std::unique_ptr<Detector> make_trt_detector(const std::string& engine_path);
std::unique_ptr<Detector> make_ort_detector(const std::string& onnx_path, const OrtOptions& opt);
inline std::unique_ptr<Detector> make_ort_detector(const std::string& onnx_path, int threads) {
  OrtOptions opt;
  opt.threads = threads;
  return make_ort_detector(onnx_path, opt);
}
// `ep` selects the ONNX Runtime execution provider (ignored by the TensorRT backend).
std::unique_ptr<Detector> make_detector(const std::string& backend, const std::string& model_path,
                                        int threads = 0, const std::string& ep = "cpu");

}  // namespace rt3d
