// Latency benchmark and raw-output dump for any detector backend, with the C++ pre- and
// post-processing included.
//
//   bench_detector --backend trt --model engines/rtdetr_fp16.engine \
//       --list data/coco/eval_files.txt --image-dir data/coco/val2017 \
//       [--dump-dir results/raw/trt_fp16] [--warmup 50] [--iters 500] \
//       [--json results/latency/v100_trt_fp16.json] [--label "V100 / TRT FP16"] [--threads N]
//
// Dump format (consumed by python -m rt3d.coco_eval --from-dump): one <stem>.bin per image with
// float32 logits [Q*C] followed by boxes [Q*4]; input_<stem>.bin holds the preprocessed tensor
// of the first image for the preprocessing parity check.
#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include "rt3d/detector.hpp"
#include "rt3d/image.hpp"
#include "rt3d/postprocess.hpp"

using namespace rt3d;
using Clock = std::chrono::steady_clock;

namespace {

struct Stats {
  double mean, p50, p90, p99, min, max;
};
Stats stats(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  auto q = [&](double p) {
    const double idx = p * (v.size() - 1);
    const size_t lo = static_cast<size_t>(idx);
    const size_t hi = std::min(lo + 1, v.size() - 1);
    return v[lo] + (v[hi] - v[lo]) * (idx - lo);
  };
  return {std::accumulate(v.begin(), v.end(), 0.0) / v.size(), q(0.5), q(0.9), q(0.99), v.front(),
          v.back()};
}
std::string json_stats(const std::vector<double>& v) {
  const Stats s = stats(v);
  std::ostringstream o;
  o.precision(4);
  o << std::fixed << "{\"mean\": " << s.mean << ", \"p50\": " << s.p50 << ", \"p90\": " << s.p90
    << ", \"p99\": " << s.p99 << ", \"min\": " << s.min << ", \"max\": " << s.max << "}";
  return o.str();
}
double rss_mb() {
  std::ifstream f("/proc/self/status");
  std::string k;
  while (f >> k)
    if (k == "VmRSS:") {
      double kb;
      f >> kb;
      return kb / 1024.0;
    }
  return -1;
}
std::string stem(const std::string& name) {
  const auto slash = name.find_last_of('/');
  std::string s = slash == std::string::npos ? name : name.substr(slash + 1);
  return s.substr(0, s.find_last_of('.'));
}
void write_floats(const std::string& path, const float* a, size_t n, const float* b = nullptr,
                  size_t m = 0) {
  std::ofstream f(path, std::ios::binary);
  f.write(reinterpret_cast<const char*>(a), static_cast<std::streamsize>(n * sizeof(float)));
  if (b) f.write(reinterpret_cast<const char*>(b), static_cast<std::streamsize>(m * sizeof(float)));
}

}  // namespace

int main(int argc, char** argv) {
  std::string backend = "trt", model, list, image_dir, dump_dir, json, label;
  int warmup = 50, iters = 500, threads = 0, max_images = -1, latency_images = 50;
  float score_thr = 0.3f;
  for (int i = 1; i < argc; ++i) {
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + argv[i]);
      return argv[++i];
    };
    const std::string a = argv[i];
    if (a == "--backend") backend = next();
    else if (a == "--model") model = next();
    else if (a == "--list") list = next();
    else if (a == "--image-dir") image_dir = next();
    else if (a == "--dump-dir") dump_dir = next();
    else if (a == "--json") json = next();
    else if (a == "--label") label = next();
    else if (a == "--warmup") warmup = std::stoi(next());
    else if (a == "--iters") iters = std::stoi(next());
    else if (a == "--threads") threads = std::stoi(next());
    else if (a == "--max-images") max_images = std::stoi(next());
    else if (a == "--score-thr") score_thr = std::stof(next());
    else {
      std::cerr << "unknown argument " << a << "\n";
      return 2;
    }
  }
  std::vector<std::string> images;
  {
    std::ifstream f(list);
    std::string n;
    while (std::getline(f, n))
      if (!n.empty()) images.push_back(image_dir.empty() ? n : image_dir + "/" + n);
  }
  if (max_images > 0 && static_cast<int>(images.size()) > max_images) images.resize(max_images);
  if (model.empty() || images.empty()) {
    std::cerr << "need --model and a non-empty --list\n";
    return 2;
  }

  try {
    const double rss0 = rss_mb();
    auto det = make_detector(backend, model, threads);
    const double rss1 = rss_mb();
    const int W = det->input_w(), H = det->input_h();
    const int Q = det->num_queries(), C = det->num_classes();
    std::vector<float> input(3 * static_cast<size_t>(W) * H), logits(static_cast<size_t>(Q) * C),
        boxes(static_cast<size_t>(Q) * 4);
    std::cerr << det->name() << ": input " << W << "x" << H << ", " << Q << " queries, " << C
              << " classes\n";

    // 1) Raw-output dump over the whole list (accuracy / parity evaluation happens in Python).
    if (!dump_dir.empty()) {
      for (size_t k = 0; k < images.size(); ++k) {
        const ImageU8 img = load_rgb(images[k]);
        preprocess_bilinear_chw(img, W, H, input.data());
        det->infer(input.data(), logits.data(), boxes.data(), nullptr);
        write_floats(dump_dir + "/" + stem(images[k]) + ".bin", logits.data(), logits.size(),
                     boxes.data(), boxes.size());
        if (k == 0) write_floats(dump_dir + "/input_" + stem(images[k]) + ".bin", input.data(),
                                 input.size());
      }
      std::cerr << "dumped " << images.size() << " outputs to " << dump_dir << "\n";
    }

    // 2) Latency: decoded images held in memory (file decoding is not part of the budget).
    if (iters > 0) {
      std::vector<ImageU8> pool;
      for (size_t k = 0; k < images.size() && static_cast<int>(pool.size()) < latency_images; ++k)
        pool.push_back(load_rgb(images[k]));
      std::vector<double> t_pre, t_inf, t_h2d, t_comp, t_d2h, t_post, t_total;
      for (int it = 0; it < warmup + iters; ++it) {
        const ImageU8& img = pool[it % pool.size()];
        const auto t0 = Clock::now();
        preprocess_bilinear_chw(img, W, H, input.data());
        const auto t1 = Clock::now();
        InferTimes tt;
        det->infer(input.data(), logits.data(), boxes.data(), &tt);
        const auto t2 = Clock::now();
        const auto dets =
            postprocess_rtdetr(logits.data(), boxes.data(), Q, C, img.width, img.height, 300, score_thr);
        const auto t3 = Clock::now();
        (void)dets;
        if (it < warmup) continue;
        auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        t_pre.push_back(ms(t0, t1));
        t_inf.push_back(ms(t1, t2));
        t_post.push_back(ms(t2, t3));
        t_total.push_back(ms(t0, t3));
        t_h2d.push_back(tt.h2d_ms);
        t_comp.push_back(tt.compute_ms);
        t_d2h.push_back(tt.d2h_ms);
      }
      const double mean_total = stats(t_total).mean;
      std::ostringstream o;
      o << "{\n  \"label\": \"" << label << "\",\n  \"backend\": \"" << det->name()
        << "\",\n  \"model\": \"" << model << "\",\n  \"input\": [" << H << ", " << W
        << "],\n  \"warmup\": " << warmup << ",\n  \"iters\": " << iters
        << ",\n  \"threads\": " << threads << ",\n  \"latency_ms\": {\n    \"preprocess\": "
        << json_stats(t_pre) << ",\n    \"infer\": " << json_stats(t_inf)
        << ",\n    \"h2d\": " << json_stats(t_h2d) << ",\n    \"compute\": " << json_stats(t_comp)
        << ",\n    \"d2h\": " << json_stats(t_d2h) << ",\n    \"postprocess\": "
        << json_stats(t_post) << ",\n    \"end_to_end\": " << json_stats(t_total)
        << "\n  },\n  \"throughput_fps\": " << 1000.0 / mean_total
        << ",\n  \"device_memory_mb\": " << det->device_memory_mb()
        << ",\n  \"host_rss_delta_mb\": " << rss1 - rss0 << "\n}\n";
      std::cout << o.str();
      if (!json.empty()) std::ofstream(json) << o.str();
    }
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
