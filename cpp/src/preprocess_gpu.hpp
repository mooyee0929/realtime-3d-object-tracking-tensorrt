#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>

namespace rt3d {

// Enqueues the detector preprocessing on `stream`: src_dev is the decoded image (HWC RGB uint8,
// src_w x src_h), dst_dev the network input (3 x dst_h x dst_w float in [0, 1]).
void preprocess_bilinear_chw_gpu(const uint8_t* src_dev, int src_w, int src_h, float* dst_dev,
                                 int dst_w, int dst_h, cudaStream_t stream);

}  // namespace rt3d
