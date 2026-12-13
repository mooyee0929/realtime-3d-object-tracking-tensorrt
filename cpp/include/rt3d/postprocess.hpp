// RT-DETR post-processing (focal-loss head): sigmoid over all query x class logits, keep the
// top-k (query, class) pairs, convert normalized cxcywh boxes to pixel xyxy.
#pragma once

#include <vector>

namespace rt3d {

struct Box2D {
  float x1, y1, x2, y2;
  float score;
  int label;  // detector class index (COCO-80 for the pretrained model)
};

// logits: [num_queries * num_classes], boxes: [num_queries * 4] (cx, cy, w, h in [0, 1]).
// Equivalent to topk(sigmoid(logits).flatten(), k) followed by score > threshold.
std::vector<Box2D> postprocess_rtdetr(const float* logits, const float* boxes, int num_queries,
                                      int num_classes, int image_w, int image_h, int top_k,
                                      float score_threshold);

}  // namespace rt3d
