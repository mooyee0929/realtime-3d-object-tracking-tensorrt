// Device version of preprocess_bilinear_chw (cpp/src/image.cpp): same sampling grid
// (half-pixel centres, edge clamp, no antialiasing), [0, 1] scaling and HWC RGB -> CHW float.
// One thread per output pixel writes all three channels.
#include <cuda_runtime.h>

#include <cstdint>

#include "preprocess_gpu.hpp"

namespace rt3d {

namespace {

__global__ void bilinear_chw_kernel(const uint8_t* __restrict__ src, int sw, int sh,
                                    float* __restrict__ dst, int dw, int dh, float sx, float sy) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= dw || y >= dh) return;
  const float fsx = fmaxf(0.0f, (x + 0.5f) * sx - 0.5f);
  const float fsy = fmaxf(0.0f, (y + 0.5f) * sy - 0.5f);
  const int i0 = min(static_cast<int>(floorf(fsx)), sw - 1);
  const int j0 = min(static_cast<int>(floorf(fsy)), sh - 1);
  const int i1 = min(i0 + 1, sw - 1), j1 = min(j0 + 1, sh - 1);
  const float wx = fsx - i0, wy = fsy - j0;
  const uint8_t* a = src + (static_cast<size_t>(j0) * sw + i0) * 3;
  const uint8_t* b = src + (static_cast<size_t>(j0) * sw + i1) * 3;
  const uint8_t* c = src + (static_cast<size_t>(j1) * sw + i0) * 3;
  const uint8_t* d = src + (static_cast<size_t>(j1) * sw + i1) * 3;
  const size_t plane = static_cast<size_t>(dw) * dh;
  const size_t o = static_cast<size_t>(y) * dw + x;
  constexpr float kInv255 = 1.0f / 255.0f;
#pragma unroll
  for (int ch = 0; ch < 3; ++ch) {
    const float top = a[ch] + (b[ch] - a[ch]) * wx;
    const float bot = c[ch] + (d[ch] - c[ch]) * wx;
    dst[ch * plane + o] = (top + (bot - top) * wy) * kInv255;
  }
}

}  // namespace

void preprocess_bilinear_chw_gpu(const uint8_t* src_dev, int src_w, int src_h, float* dst_dev,
                                 int dst_w, int dst_h, cudaStream_t stream) {
  const dim3 block(32, 8);
  const dim3 grid((dst_w + block.x - 1) / block.x, (dst_h + block.y - 1) / block.y);
  bilinear_chw_kernel<<<grid, block, 0, stream>>>(
      src_dev, src_w, src_h, dst_dev, dst_w, dst_h, static_cast<float>(src_w) / dst_w,
      static_cast<float>(src_h) / dst_h);
}

}  // namespace rt3d
