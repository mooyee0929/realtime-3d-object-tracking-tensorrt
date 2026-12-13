#include "rt3d/postprocess.hpp"

#include <algorithm>
#include <cmath>

namespace rt3d {

std::vector<Box2D> postprocess_rtdetr(const float* logits, const float* boxes, int num_queries,
                                      int num_classes, int image_w, int image_h, int top_k,
                                      float score_threshold) {
  // Threshold in logit space first (sigmoid is monotonic), then sort the survivors.
  const float thr = std::max(score_threshold, 1e-7f);
  const float logit_thr = std::log(thr / (1.0f - thr));
  struct Cand {
    float logit;
    int idx;
  };
  std::vector<Cand> cands;
  const int n = num_queries * num_classes;
  for (int i = 0; i < n; ++i)
    if (logits[i] > logit_thr) cands.push_back({logits[i], i});
  const size_t k = std::min<size_t>(cands.size(), static_cast<size_t>(top_k));
  std::partial_sort(cands.begin(), cands.begin() + k, cands.end(), [](const Cand& a, const Cand& b) {
    return a.logit != b.logit ? a.logit > b.logit : a.idx < b.idx;
  });
  std::vector<Box2D> out;
  out.reserve(k);
  for (size_t r = 0; r < k; ++r) {
    const int q = cands[r].idx / num_classes;
    const int c = cands[r].idx % num_classes;
    const float* b = boxes + 4 * q;
    const float cx = b[0] * image_w, cy = b[1] * image_h;
    const float w = b[2] * image_w, h = b[3] * image_h;
    out.push_back({cx - 0.5f * w, cy - 0.5f * h, cx + 0.5f * w, cy + 0.5f * h,
                   1.0f / (1.0f + std::exp(-cands[r].logit)), c});
  }
  return out;
}

}  // namespace rt3d
