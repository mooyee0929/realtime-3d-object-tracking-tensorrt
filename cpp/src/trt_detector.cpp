// Native TensorRT backend: deserializes an engine, runs enqueueV3 on a dedicated stream with
// pinned host buffers, and times H2D / compute / D2H with CUDA events.
#include <NvInfer.h>

#include <chrono>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <vector>

#include "rt3d/detector.hpp"
#include "trt_common.hpp"

namespace rt3d {

namespace {

size_t volume(const nvinfer1::Dims& d) {
  size_t v = 1;
  for (int i = 0; i < d.nbDims; ++i) v *= static_cast<size_t>(d.d[i]);
  return v;
}

class TrtDetector final : public Detector {
 public:
  explicit TrtDetector(const std::string& path) {
    size_t free0 = 0, total = 0;
    cudaFree(nullptr);  // create the CUDA context first so it is not counted below
    cuda_check(cudaMemGetInfo(&free0, &total), "cudaMemGetInfo");
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open engine " + path);
    const std::vector<char> blob((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    runtime_.reset(nvinfer1::createInferRuntime(logger_));
    engine_.reset(runtime_->deserializeCudaEngine(blob.data(), blob.size()));
    if (!engine_) throw std::runtime_error("engine deserialization failed: " + path);
    ctx_.reset(engine_->createExecutionContext());
    cuda_check(cudaStreamCreate(&stream_), "stream");
    for (int i = 0; i < engine_->getNbIOTensors(); ++i) {
      const char* name = engine_->getIOTensorName(i);
      const auto dims = engine_->getTensorShape(name);
      const bool is_input = engine_->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT;
      if (engine_->getTensorDataType(name) != nvinfer1::DataType::kFLOAT)
        throw std::runtime_error(std::string("expected float I/O tensor: ") + name);
      Buf b{name, volume(dims), nullptr, nullptr};
      cuda_check(cudaMalloc(&b.dev, b.count * sizeof(float)), "cudaMalloc io");
      cuda_check(cudaMallocHost(&b.host, b.count * sizeof(float)), "cudaMallocHost io");
      ctx_->setTensorAddress(name, b.dev);
      if (is_input) {
        in_h_ = static_cast<int>(dims.d[2]);
        in_w_ = static_cast<int>(dims.d[3]);
        input_ = b;
      } else if (dims.d[dims.nbDims - 1] == 4) {
        boxes_ = b;
        queries_ = static_cast<int>(dims.d[1]);
      } else {
        logits_ = b;
        classes_ = static_cast<int>(dims.d[dims.nbDims - 1]);
      }
    }
    if (!input_.dev || !boxes_.dev || !logits_.dev) throw std::runtime_error("unexpected engine I/O");
    for (auto* e : {&e0_, &e1_, &e2_, &e3_}) cuda_check(cudaEventCreate(e), "event");
    size_t free1 = 0;
    cuda_check(cudaMemGetInfo(&free1, &total), "cudaMemGetInfo");
    device_mb_ = (static_cast<double>(free0) - static_cast<double>(free1)) / (1 << 20);
  }
  double device_memory_mb() const override { return device_mb_; }

  ~TrtDetector() override {
    for (auto* b : {&input_, &boxes_, &logits_}) {
      cudaFree(b->dev);
      cudaFreeHost(b->host);
    }
    for (auto e : {e0_, e1_, e2_, e3_}) cudaEventDestroy(e);
    cudaStreamDestroy(stream_);
  }

  void infer(const float* input, float* logits, float* boxes, InferTimes* times) override {
    const auto t0 = std::chrono::steady_clock::now();
    std::memcpy(input_.host, input, input_.count * sizeof(float));
    cudaEventRecord(e0_, stream_);
    cudaMemcpyAsync(input_.dev, input_.host, input_.count * sizeof(float), cudaMemcpyHostToDevice,
                    stream_);
    cudaEventRecord(e1_, stream_);
    if (!ctx_->enqueueV3(stream_)) throw std::runtime_error("enqueueV3 failed");
    cudaEventRecord(e2_, stream_);
    cudaMemcpyAsync(logits_.host, logits_.dev, logits_.count * sizeof(float),
                    cudaMemcpyDeviceToHost, stream_);
    cudaMemcpyAsync(boxes_.host, boxes_.dev, boxes_.count * sizeof(float), cudaMemcpyDeviceToHost,
                    stream_);
    cudaEventRecord(e3_, stream_);
    cuda_check(cudaStreamSynchronize(stream_), "sync");
    std::memcpy(logits, logits_.host, logits_.count * sizeof(float));
    std::memcpy(boxes, boxes_.host, boxes_.count * sizeof(float));
    if (times) {
      float a = 0, b = 0, c = 0;
      cudaEventElapsedTime(&a, e0_, e1_);
      cudaEventElapsedTime(&b, e1_, e2_);
      cudaEventElapsedTime(&c, e2_, e3_);
      times->h2d_ms = a;
      times->compute_ms = b;
      times->d2h_ms = c;
      times->total_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
  }

  std::string name() const override { return "tensorrt"; }

 private:
  struct Buf {
    std::string name;
    size_t count = 0;
    void* dev = nullptr;
    void* host = nullptr;
  };
  TrtLogger logger_;
  std::unique_ptr<nvinfer1::IRuntime> runtime_;
  std::unique_ptr<nvinfer1::ICudaEngine> engine_;
  std::unique_ptr<nvinfer1::IExecutionContext> ctx_;
  cudaStream_t stream_ = nullptr;
  cudaEvent_t e0_{}, e1_{}, e2_{}, e3_{};
  Buf input_, boxes_, logits_;
  double device_mb_ = 0;
};

}  // namespace

std::unique_ptr<Detector> make_trt_detector(const std::string& path) {
  return std::make_unique<TrtDetector>(path);
}

}  // namespace rt3d
