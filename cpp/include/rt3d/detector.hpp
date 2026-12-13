// Backend-independent interface of the 2-D detector: CHW float input in [0, 1], RT-DETR raw
// outputs (logits [Q x C], boxes [Q x 4] normalized cxcywh). Pre/post-processing live outside
// the backend so every backend runs exactly the same C++ code around the network.
#pragma once

#include <memory>
#include <string>
#include <vector>

namespace rt3d {

struct InferTimes {
  double h2d_ms = 0, compute_ms = 0, d2h_ms = 0;  // backend-internal stages (GPU backends)
  double total_ms = 0;                           // wall time of infer()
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
  int input_w() const { return in_w_; }
  int input_h() const { return in_h_; }
  int num_queries() const { return queries_; }
  int num_classes() const { return classes_; }

 protected:
  int in_w_ = 640, in_h_ = 640, queries_ = 300, classes_ = 80;
};

// Factories; each throws std::runtime_error when the backend was not compiled in.
std::unique_ptr<Detector> make_trt_detector(const std::string& engine_path);
std::unique_ptr<Detector> make_ort_detector(const std::string& onnx_path, int threads);
std::unique_ptr<Detector> make_detector(const std::string& backend, const std::string& model_path,
                                        int threads = 0);

}  // namespace rt3d
