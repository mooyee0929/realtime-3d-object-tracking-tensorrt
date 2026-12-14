// Latency benchmark and raw-output dump for any detector backend, with the C++ pre- and
// post-processing included.
//
//   bench_detector --backend trt --model engines/rtdetr_fp16.engine \
//       --list data/coco/eval_files.txt --image-dir data/coco/val2017 \
//       [--dump-dir results/raw/trt_fp16] [--warmup 50] [--iters 500] \
//       [--json results/latency/v100_trt_fp16.json] [--label "V100 / TRT FP16"] [--threads N]
//       [--ep cpu|coreml]   (ONNX Runtime execution provider, --backend onnx)
//
// --device-preprocess: TensorRT fast path (uint8 upload + CUDA resize kernel, see
// Detector::infer_image); --cuda-graph also replays the whole frame as one CUDA graph.
// --throughput-workers K: after the latency run, K threads, each with its own engine context
// and stream, process frames concurrently; reports frames/s and per-frame latency.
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
#include <thread>
#include <atomic>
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
  std::string backend = "trt", model, list, image_dir, dump_dir, json, label, ep = "cpu";
  int warmup = 50, iters = 500, threads = 0, max_images = -1, latency_images = 50;
  float score_thr = 0.3f;
  bool device_pre = false, cuda_graph = false;
  int tp_workers = 0;
  for (int i = 1; i < argc; ++i) {
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + argv[i]);
      return argv[++i];
    };
    const std::string a = argv[i];
    if (a == "--backend") backend = next();
    else if (a == "--model") model = next();
    else if (a == "--ep") ep = next();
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
    else if (a == "--device-preprocess") device_pre = true;
    else if (a == "--cuda-graph") cuda_graph = device_pre = true;
    else if (a == "--throughput-workers") tp_workers = std::stoi(next());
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
    auto det = make_detector(backend, model, threads, ep);
    const double rss1 = rss_mb();
    if (device_pre && !det->has_device_preprocess())
      throw std::runtime_error(det->name() + " has no device preprocessing");
    DeviceOptions dopt;
    dopt.cuda_graph = cuda_graph;
    det->set_device_options(dopt);
    // One frame: preprocessing + network; `pre_ms` gets the preprocessing time.
    auto run = [&](Detector& d, const ImageU8& img, std::vector<float>& in, std::vector<float>& lg,
                   std::vector<float>& bx, InferTimes* tt, double* pre_ms) {
      if (device_pre) {
        d.infer_image(img, lg.data(), bx.data(), tt);
        if (pre_ms) *pre_ms = tt ? tt->preprocess_ms : 0;
        return;
      }
      const auto a = Clock::now();
      preprocess_bilinear_chw(img, d.input_w(), d.input_h(), in.data());
      if (pre_ms) *pre_ms = std::chrono::duration<double, std::milli>(Clock::now() - a).count();
      d.infer(in.data(), lg.data(), bx.data(), tt);
    };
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
        run(*det, img, input, logits, boxes, nullptr, nullptr);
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
        InferTimes tt;
        double pre = 0;
        run(*det, img, input, logits, boxes, &tt, &pre);
        const auto t2 = Clock::now();
        const auto dets =
            postprocess_rtdetr(logits.data(), boxes.data(), Q, C, img.width, img.height, 300, score_thr);
        const auto t3 = Clock::now();
        (void)dets;
        if (it < warmup) continue;
        auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        t_pre.push_back(pre);
        t_inf.push_back(ms(t0, t2) - (device_pre ? 0.0 : pre));
        t_post.push_back(ms(t2, t3));
        t_total.push_back(ms(t0, t3));
        t_h2d.push_back(tt.h2d_ms);
        t_comp.push_back(tt.compute_ms);
        t_d2h.push_back(tt.d2h_ms);
      }
      const double mean_total = stats(t_total).mean;
      // Concurrent workers: frames/s with K engine contexts on one GPU.
      std::string tp_json = "null";
      if (tp_workers > 0) {
        std::vector<std::unique_ptr<Detector>> dets;
        for (int w = 0; w < tp_workers; ++w) {
          dets.push_back(make_detector(backend, model, threads, ep));
          dets.back()->set_device_options(dopt);
        }
        std::atomic<int> next{0};
        const int total = iters;
        std::vector<std::vector<double>> lat(tp_workers);
        {
          std::vector<float> in(input.size()), lg(logits.size()), bx(boxes.size());
          for (int w = 0; w < tp_workers; ++w)
            for (int k = 0; k < 20; ++k) run(*dets[w], pool[k % pool.size()], in, lg, bx, nullptr, nullptr);
        }
        auto worker = [&](int w) {
          std::vector<float> in(input.size()), lg(logits.size()), bx(boxes.size());
          int k;
          while ((k = next.fetch_add(1)) < total) {
            const auto a = Clock::now();
            run(*dets[w], pool[k % pool.size()], in, lg, bx, nullptr, nullptr);
            (void)postprocess_rtdetr(lg.data(), bx.data(), Q, C, pool[k % pool.size()].width,
                                     pool[k % pool.size()].height, 300, score_thr);
            lat[w].push_back(std::chrono::duration<double, std::milli>(Clock::now() - a).count());
          }
        };
        std::vector<std::thread> th;
        const auto a = Clock::now();
        for (int w = 0; w < tp_workers; ++w) th.emplace_back(worker, w);
        for (auto& t : th) t.join();
        const double wall = std::chrono::duration<double, std::milli>(Clock::now() - a).count();
        std::vector<double> all;
        for (auto& v : lat) all.insert(all.end(), v.begin(), v.end());
        std::ostringstream tj;
        tj << "{\"workers\": " << tp_workers << ", \"frames\": " << total
           << ", \"fps\": " << 1000.0 * total / wall
           << ", \"latency_ms\": " << json_stats(all) << "}";
        tp_json = tj.str();
      }
      std::ostringstream o;
      o << "{\n  \"label\": \"" << label << "\",\n  \"backend\": \"" << det->name()
        << "\",\n  \"model\": \"" << model << "\",\n  \"input\": [" << H << ", " << W
        << "],\n  \"warmup\": " << warmup << ",\n  \"iters\": " << iters
        << ",\n  \"threads\": " << threads << ",\n  \"latency_ms\": {\n    \"preprocess\": "
        << json_stats(t_pre) << ",\n    \"infer\": " << json_stats(t_inf)
        << ",\n    \"h2d\": " << json_stats(t_h2d) << ",\n    \"compute\": " << json_stats(t_comp)
        << ",\n    \"d2h\": " << json_stats(t_d2h) << ",\n    \"postprocess\": "
        << json_stats(t_post) << ",\n    \"end_to_end\": " << json_stats(t_total)
        << "\n  },\n  \"device_preprocess\": " << (device_pre ? "true" : "false")
        << ",\n  \"cuda_graph\": " << (cuda_graph ? "true" : "false")
        << ",\n  \"concurrent\": " << tp_json
        << ",\n  \"throughput_fps\": " << 1000.0 / mean_total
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
