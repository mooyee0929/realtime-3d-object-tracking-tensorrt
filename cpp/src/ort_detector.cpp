// ONNX Runtime backend through the official C++ API: CPU execution provider, or the CoreML EP
// on Apple silicon (official onnxruntime-osx-arm64 release builds include it).
#include <algorithm>
#include <array>
#include <chrono>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include "onnxruntime_cxx_api.h"
#include "rt3d/detector.hpp"

namespace rt3d {

namespace {
class OrtDetector final : public Detector {
 public:
  OrtDetector(const std::string& path, const OrtOptions& opt)
      : env_(ORT_LOGGING_LEVEL_WARNING, "rt3d"), mem_(Ort::MemoryInfo::CreateCpu(
                                                     OrtArenaAllocator, OrtMemTypeDefault)) {
    Ort::SessionOptions so;
    if (opt.threads > 0) so.SetIntraOpNumThreads(opt.threads);
    so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    if (opt.ep == "cpu") {
      name_ = "onnxruntime-cpu";
    } else if (opt.ep == "coreml") {
      const auto avail = Ort::GetAvailableProviders();
      if (std::find(avail.begin(), avail.end(), "CoreMLExecutionProvider") == avail.end())
        throw std::runtime_error("this ONNX Runtime build has no CoreML execution provider");
      so.AppendExecutionProvider("CoreML", std::unordered_map<std::string, std::string>{
                                               {"ModelFormat", opt.coreml_format},
                                               {"MLComputeUnits", opt.coreml_units}});
      name_ = "onnxruntime-coreml";
    } else {
      throw std::runtime_error("unknown ONNX Runtime execution provider: " + opt.ep +
                               " (use cpu or coreml)");
    }
    if (opt.no_cpu_fallback) so.AddConfigEntry("session.disable_cpu_ep_fallback", "1");
    session_ = std::make_unique<Ort::Session>(env_, path.c_str(), so);
    const auto in_shape = session_->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    if (in_shape.size() != 4) throw std::runtime_error("expected NCHW input");
    in_h_ = static_cast<int>(in_shape[2]);
    in_w_ = static_cast<int>(in_shape[3]);
    const auto lg = session_->GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    queries_ = static_cast<int>(lg[1]);
    classes_ = static_cast<int>(lg[2]);
    Ort::AllocatorWithDefaultOptions alloc;
    in_name_ = session_->GetInputNameAllocated(0, alloc).get();
    out_names_ = {session_->GetOutputNameAllocated(0, alloc).get(),
                  session_->GetOutputNameAllocated(1, alloc).get()};
  }

  void infer(const float* input, float* logits, float* boxes, InferTimes* times) override {
    const auto t0 = std::chrono::steady_clock::now();
    const std::array<int64_t, 4> in_shape{1, 3, in_h_, in_w_};
    const std::array<int64_t, 3> lg_shape{1, queries_, classes_};
    const std::array<int64_t, 3> bx_shape{1, queries_, 4};
    Ort::Value in = Ort::Value::CreateTensor<float>(mem_, const_cast<float*>(input),
                                                    3 * static_cast<size_t>(in_h_) * in_w_,
                                                    in_shape.data(), in_shape.size());
    std::array<Ort::Value, 2> outs{
        Ort::Value::CreateTensor<float>(mem_, logits, static_cast<size_t>(queries_) * classes_,
                                        lg_shape.data(), lg_shape.size()),
        Ort::Value::CreateTensor<float>(mem_, boxes, static_cast<size_t>(queries_) * 4,
                                        bx_shape.data(), bx_shape.size())};
    const char* in_names[] = {in_name_.c_str()};
    const char* out_names[] = {out_names_[0].c_str(), out_names_[1].c_str()};
    session_->Run(Ort::RunOptions{nullptr}, in_names, &in, 1, out_names, outs.data(), 2);
    if (times) {
      times->total_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      times->compute_ms = times->total_ms;
    }
  }
  std::string name() const override { return name_; }

 private:
  Ort::Env env_;
  Ort::MemoryInfo mem_;
  std::unique_ptr<Ort::Session> session_;
  std::string name_;
  std::string in_name_;
  std::array<std::string, 2> out_names_;
};
}  // namespace

std::unique_ptr<Detector> make_ort_detector(const std::string& path, const OrtOptions& opt) {
  return std::make_unique<OrtDetector>(path, opt);
}

}  // namespace rt3d
