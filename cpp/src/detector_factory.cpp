#include <stdexcept>

#include "rt3d/detector.hpp"

namespace rt3d {

#ifndef RT3D_WITH_TRT
std::unique_ptr<Detector> make_trt_detector(const std::string&) {
  throw std::runtime_error("built without TensorRT (RT3D_WITH_TRT=OFF)");
}
#endif
#ifndef RT3D_WITH_ORT
std::unique_ptr<Detector> make_ort_detector(const std::string&, int) {
  throw std::runtime_error("built without ONNX Runtime (RT3D_WITH_ORT=OFF)");
}
#endif

std::unique_ptr<Detector> make_detector(const std::string& backend, const std::string& path,
                                        int threads) {
  if (backend == "trt") return make_trt_detector(path);
  if (backend == "onnx" || backend == "ort") return make_ort_detector(path, threads);
  throw std::runtime_error("unknown backend: " + backend + " (use trt or onnx)");
}

}  // namespace rt3d
