// Execution-provider parity: runs one ONNX detector through the C++ ONNX Runtime backend twice,
// on the CPU EP (reference) and on another EP (CoreML), with identical inputs, and compares the
// raw outputs. Exit code 0 only if every output element is within tolerance.
//
//   ort_ep_parity --model tiny_detector.onnx --ep coreml [--units ALL|CPUOnly|...]
//       [--format MLProgram|NeuralNetwork] [--atol 1e-4] [--rtol 1e-4] [--inputs 8]
//       [--allow-cpu-fallback] [--json out.json]
//
// An element passes if |ep - cpu| <= atol + rtol * |cpu|. By default the EP session is created
// with CPU fallback disabled, so the comparison fails loudly instead of silently running the
// unsupported part of the graph on the CPU EP.
//
// Inputs: one synthetic image (gradient + rectangles) through the C++ preprocessing, then
// uniform random tensors in [0, 1] from a fixed seed.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "rt3d/detector.hpp"
#include "rt3d/image.hpp"

using namespace rt3d;

namespace {

ImageU8 synthetic_image(int w, int h) {
  ImageU8 img;
  img.width = w;
  img.height = h;
  img.data.resize(static_cast<size_t>(w) * h * 3);
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) {
      uint8_t* p = img.px(x, y);
      p[0] = static_cast<uint8_t>(255 * x / std::max(1, w - 1));
      p[1] = static_cast<uint8_t>(255 * y / std::max(1, h - 1));
      p[2] = static_cast<uint8_t>(((x / 16) + (y / 16)) % 2 ? 200 : 40);
    }
  // A few solid "objects".
  const int rects[3][7] = {{w / 8, h / 6, w / 3, h / 2, 230, 30, 30},
                           {w / 2, h / 3, w - w / 10, h - h / 8, 20, 220, 60},
                           {w / 4, h / 2, w / 2, h - h / 20, 250, 250, 250}};
  for (const auto& r : rects)
    for (int y = r[1]; y < r[3]; ++y)
      for (int x = r[0]; x < r[2]; ++x) {
        uint8_t* p = img.px(x, y);
        p[0] = static_cast<uint8_t>(r[4]), p[1] = static_cast<uint8_t>(r[5]),
        p[2] = static_cast<uint8_t>(r[6]);
      }
  return img;
}

struct Cmp {
  double max_abs = 0, max_ratio = 0;  // ratio = |d| / (atol + rtol |ref|); pass iff <= 1
  size_t n = 0, bad = 0;
};

void compare(const std::vector<float>& ref, const std::vector<float>& got, double atol,
             double rtol, Cmp& c) {
  for (size_t i = 0; i < ref.size(); ++i) {
    const double d = std::abs(static_cast<double>(got[i]) - ref[i]);
    const double tol = atol + rtol * std::abs(static_cast<double>(ref[i]));
    c.max_abs = std::max(c.max_abs, d);
    c.max_ratio = std::max(c.max_ratio, d / tol);
    c.bad += !(d <= tol);  // NaN counts as bad
    ++c.n;
  }
}

std::string cmp_json(const Cmp& c) {
  std::ostringstream o;
  o.precision(6);
  o << "{\"max_abs\": " << c.max_abs << ", \"max_tol_ratio\": " << c.max_ratio
    << ", \"elements\": " << c.n << ", \"out_of_tol\": " << c.bad << "}";
  return o.str();
}

}  // namespace

int main(int argc, char** argv) {
  std::string model, json;
  OrtOptions ep;
  ep.ep = "coreml";
  ep.no_cpu_fallback = true;
  double atol = 1e-4, rtol = 1e-4;
  int n_inputs = 8, top_k = 20;
  for (int i = 1; i < argc; ++i) {
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + argv[i]);
      return argv[++i];
    };
    const std::string a = argv[i];
    if (a == "--model") model = next();
    else if (a == "--ep") ep.ep = next();
    else if (a == "--units") ep.coreml_units = next();
    else if (a == "--format") ep.coreml_format = next();
    else if (a == "--atol") atol = std::stod(next());
    else if (a == "--rtol") rtol = std::stod(next());
    else if (a == "--inputs") n_inputs = std::stoi(next());
    else if (a == "--allow-cpu-fallback") ep.no_cpu_fallback = false;
    else if (a == "--json") json = next();
    else {
      std::cerr << "usage: ort_ep_parity --model M.onnx [--ep coreml] [--units ALL] "
                   "[--format MLProgram] [--atol A] [--rtol R] [--inputs N] "
                   "[--allow-cpu-fallback] [--json F]\n";
      return 2;
    }
  }
  if (model.empty()) {
    std::cerr << "need --model\n";
    return 2;
  }

  try {
    OrtOptions cpu;
    auto ref = make_ort_detector(model, cpu);
    auto det = make_ort_detector(model, ep);
    const int W = ref->input_w(), H = ref->input_h(), Q = ref->num_queries(),
              C = ref->num_classes();
    std::cerr << "reference " << ref->name() << ", test " << det->name() << " (" << ep.coreml_format
              << ", " << ep.coreml_units << (ep.no_cpu_fallback ? ", no CPU fallback" : "")
              << "): input " << W << "x" << H << ", " << Q << " queries, " << C << " classes\n";

    std::vector<std::vector<float>> inputs;
    {
      std::vector<float> t(3 * static_cast<size_t>(W) * H);
      preprocess_bilinear_chw(synthetic_image(2 * W + 37, H + H / 2), W, H, t.data());
      inputs.push_back(t);
      std::mt19937 gen(1234);
      std::uniform_real_distribution<float> u(0.f, 1.f);
      for (int k = 1; k < n_inputs; ++k) {
        for (auto& v : t) v = u(gen);
        inputs.push_back(t);
      }
    }

    Cmp c_logits, c_boxes;
    double topk_overlap_min = 1.0, ms_ref = 0, ms_det = 0;
    std::vector<float> lr(static_cast<size_t>(Q) * C), br(static_cast<size_t>(Q) * 4),
        lt(lr.size()), bt(br.size());
    // Warm-up (CoreML compiles the model on the first run).
    det->infer(inputs[0].data(), lt.data(), bt.data(), nullptr);
    ref->infer(inputs[0].data(), lr.data(), br.data(), nullptr);
    for (const auto& in : inputs) {
      InferTimes tr, td;
      ref->infer(in.data(), lr.data(), br.data(), &tr);
      det->infer(in.data(), lt.data(), bt.data(), &td);
      ms_ref += tr.total_ms / inputs.size();
      ms_det += td.total_ms / inputs.size();
      compare(lr, lt, atol, rtol, c_logits);
      compare(br, bt, atol, rtol, c_boxes);
      // Informational: overlap of the top-k (query, class) pairs, i.e. the candidates the
      // RT-DETR postprocessing keeps (sigmoid is monotonic, so ranking by logit is the same).
      auto pairs = [&](const std::vector<float>& l, const std::vector<float>&) {
        std::vector<int> idx(l.size());
        for (size_t i = 0; i < idx.size(); ++i) idx[i] = static_cast<int>(i);
        const int k = std::min<int>(top_k, static_cast<int>(idx.size()));
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                          [&](int x, int y) { return l[x] > l[y]; });
        return std::set<int>(idx.begin(), idx.begin() + k);
      };
      const auto a = pairs(lr, br), b = pairs(lt, bt);
      int common = 0;
      for (const auto& p : a) common += b.count(p) > 0;
      topk_overlap_min = std::min(topk_overlap_min, a.empty() ? 1.0 : double(common) / a.size());
    }

    const bool pass = c_logits.bad == 0 && c_boxes.bad == 0;
    std::ostringstream o;
    o.precision(6);
    o << "{\n  \"model\": \"" << model << "\",\n  \"reference\": \"" << ref->name()
      << "\",\n  \"test\": \"" << det->name() << "\",\n  \"coreml_format\": \""
      << ep.coreml_format << "\",\n  \"coreml_units\": \"" << ep.coreml_units
      << "\",\n  \"cpu_fallback\": " << (ep.no_cpu_fallback ? "false" : "true")
      << ",\n  \"inputs\": " << inputs.size() << ",\n  \"atol\": " << atol
      << ",\n  \"rtol\": " << rtol << ",\n  \"logits\": " << cmp_json(c_logits)
      << ",\n  \"boxes\": " << cmp_json(c_boxes) << ",\n  \"top" << top_k
      << "_overlap_min\": " << topk_overlap_min << ",\n  \"infer_ms_mean\": {\"reference\": "
      << ms_ref << ", \"test\": " << ms_det << "},\n  \"pass\": " << (pass ? "true" : "false")
      << "\n}\n";
    std::cout << o.str();
    if (!json.empty()) std::ofstream(json) << o.str();
    if (!pass) std::cerr << "PARITY FAILED\n";
    return pass ? 0 : 1;
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
}
