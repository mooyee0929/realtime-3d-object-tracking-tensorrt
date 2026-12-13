#pragma once

#include <NvInfer.h>
#include <cuda_runtime_api.h>

#include <iostream>
#include <stdexcept>
#include <string>

namespace rt3d {

class TrtLogger : public nvinfer1::ILogger {
 public:
  explicit TrtLogger(Severity min = Severity::kWARNING) : min_(min) {}
  void log(Severity s, const char* msg) noexcept override {
    if (s <= min_) std::cerr << "[TRT] " << msg << "\n";
  }

 private:
  Severity min_;
};

inline void cuda_check(cudaError_t e, const char* what) {
  if (e != cudaSuccess)
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

}  // namespace rt3d
