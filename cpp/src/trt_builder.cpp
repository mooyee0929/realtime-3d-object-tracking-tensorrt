#include "rt3d/trt_builder.hpp"

#include <NvOnnxParser.h>

#include <chrono>
#include <fstream>
#include <iterator>
#include <memory>

#include "rt3d/image.hpp"
#include "trt_common.hpp"

namespace rt3d {

namespace {

class ImageCalibrator final : public nvinfer1::IInt8EntropyCalibrator2 {
 public:
  ImageCalibrator(std::vector<std::string> images, int batch, int w, int h, std::string cache)
      : images_(std::move(images)), batch_(batch), w_(w), h_(h), cache_path_(std::move(cache)) {
    host_.resize(static_cast<size_t>(batch_) * 3 * w_ * h_);
    cuda_check(cudaMalloc(&dev_, host_.size() * sizeof(float)), "cudaMalloc calib");
  }
  ~ImageCalibrator() override { cudaFree(dev_); }

  int32_t getBatchSize() const noexcept override { return batch_; }

  bool getBatch(void* bindings[], const char* /*names*/[], int32_t /*n*/) noexcept override {
    if (next_ + batch_ > images_.size()) return false;
    try {
      const size_t per = 3 * static_cast<size_t>(w_) * h_;
      for (int b = 0; b < batch_; ++b)
        preprocess_bilinear_chw(load_rgb(images_[next_ + b]), w_, h_, host_.data() + b * per);
      cuda_check(cudaMemcpy(dev_, host_.data(), host_.size() * sizeof(float),
                            cudaMemcpyHostToDevice),
                 "calib H2D");
    } catch (const std::exception& e) {
      std::cerr << "calibration batch failed: " << e.what() << "\n";
      return false;
    }
    next_ += batch_;
    bindings[0] = dev_;
    if (next_ % (batch_ * 8) == 0) std::cerr << "  calibrated " << next_ << " images\n";
    return true;
  }

  const void* readCalibrationCache(size_t& length) noexcept override {
    cache_.clear();
    std::ifstream f(cache_path_, std::ios::binary);
    if (f) cache_.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    length = cache_.size();
    return cache_.empty() ? nullptr : cache_.data();
  }

  void writeCalibrationCache(const void* data, size_t length) noexcept override {
    if (cache_path_.empty()) return;
    std::ofstream f(cache_path_, std::ios::binary);
    f.write(static_cast<const char*>(data), static_cast<std::streamsize>(length));
  }

 private:
  std::vector<std::string> images_;
  int batch_, w_, h_;
  std::string cache_path_;
  std::vector<float> host_;
  void* dev_ = nullptr;
  size_t next_ = 0;
  std::vector<char> cache_;
};

}  // namespace

double build_engine(const EngineBuildOptions& opt) {
  const auto t0 = std::chrono::steady_clock::now();
  TrtLogger logger(opt.verbose ? nvinfer1::ILogger::Severity::kINFO
                               : nvinfer1::ILogger::Severity::kWARNING);
  std::unique_ptr<nvinfer1::IBuilder> builder(nvinfer1::createInferBuilder(logger));
  const auto flags =
      1U << static_cast<uint32_t>(nvinfer1::NetworkDefinitionCreationFlag::kEXPLICIT_BATCH);
  std::unique_ptr<nvinfer1::INetworkDefinition> net(builder->createNetworkV2(flags));
  std::unique_ptr<nvonnxparser::IParser> parser(nvonnxparser::createParser(*net, logger));
  if (!parser->parseFromFile(opt.onnx_path.c_str(),
                             static_cast<int>(nvinfer1::ILogger::Severity::kWARNING))) {
    for (int i = 0; i < parser->getNbErrors(); ++i)
      std::cerr << parser->getError(i)->desc() << "\n";
    throw std::runtime_error("ONNX parse failed: " + opt.onnx_path);
  }
  std::unique_ptr<nvinfer1::IBuilderConfig> cfg(builder->createBuilderConfig());
  cfg->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, opt.workspace_mb << 20);

  std::unique_ptr<ImageCalibrator> calib;
  if (opt.precision == "fp16" || opt.precision == "int8" || opt.precision == "int8-qdq")
    cfg->setFlag(nvinfer1::BuilderFlag::kFP16);
  if (opt.precision == "int8-qdq") {
    // Explicit quantization: the ONNX graph carries QuantizeLinear / DequantizeLinear pairs
    // (scales from offline calibration), TensorRT fuses them into INT8 kernels; no calibrator.
    if (!builder->platformHasFastInt8()) std::cerr << "warning: no fast INT8 on this GPU\n";
    cfg->setFlag(nvinfer1::BuilderFlag::kINT8);
  } else if (opt.precision == "int8") {
    if (!builder->platformHasFastInt8()) std::cerr << "warning: no fast INT8 on this GPU\n";
    cfg->setFlag(nvinfer1::BuilderFlag::kINT8);
    const auto dims = net->getInput(0)->getDimensions();
    if (dims.d[0] != 1) throw std::runtime_error("expected a static batch-1 network");
    // The network has batch 1, so the calibrator also feeds batch 1 (batch_ = 1 per call).
    calib = std::make_unique<ImageCalibrator>(opt.calib_images, 1, dims.d[3], dims.d[2],
                                              opt.calib_cache);
    cfg->setInt8Calibrator(calib.get());
  } else if (opt.precision != "fp32" && opt.precision != "fp16") {
    throw std::runtime_error("precision must be fp32, fp16, int8 or int8-qdq");
  }

  std::unique_ptr<nvinfer1::IHostMemory> plan(builder->buildSerializedNetwork(*net, *cfg));
  if (!plan) throw std::runtime_error("engine build failed");
  std::ofstream f(opt.engine_path, std::ios::binary);
  f.write(static_cast<const char*>(plan->data()), static_cast<std::streamsize>(plan->size()));
  if (!f) throw std::runtime_error("cannot write " + opt.engine_path);
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace rt3d
