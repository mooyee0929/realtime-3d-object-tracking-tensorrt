#include "rt3d/image.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>

#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wunused-but-set-variable"
#endif
#include "stb/stb_image.h"
#include "stb/stb_image_write.h"
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

namespace rt3d {

std::vector<uint8_t> read_bytes(const std::string& path) {
  std::vector<uint8_t> buf;
  const auto sep = path.find("::");
  FILE* f = nullptr;
  bool is_pipe = false;
  if (sep == std::string::npos) {
    f = std::fopen(path.c_str(), "rb");
  } else {
    // Single quotes keep the shell from expanding anything in the archive or member name.
    auto quote = [](const std::string& x) {
      std::string q = "'";
      for (char c : x) q += c == '\'' ? std::string("'\\''") : std::string(1, c);
      return q + "'";
    };
    const std::string cmd = "unzip -p " + quote(path.substr(0, sep)) + " " + quote(path.substr(sep + 2));
    f = popen(cmd.c_str(), "r");
    is_pipe = true;
  }
  if (!f) throw std::runtime_error("cannot open " + path);
  uint8_t chunk[1 << 16];
  size_t n;
  while ((n = std::fread(chunk, 1, sizeof(chunk), f)) > 0) buf.insert(buf.end(), chunk, chunk + n);
  const int rc = is_pipe ? pclose(f) : std::fclose(f);
  if (rc != 0 || buf.empty()) throw std::runtime_error("cannot read " + path);
  return buf;
}

ImageU8 decode_rgb(const std::vector<uint8_t>& enc) {
  int w = 0, h = 0, c = 0;
  unsigned char* p = stbi_load_from_memory(enc.data(), static_cast<int>(enc.size()), &w, &h, &c, 3);
  if (!p) throw std::runtime_error("cannot decode image");
  ImageU8 img;
  img.width = w;
  img.height = h;
  img.channels = 3;
  img.data.assign(p, p + static_cast<size_t>(w) * h * 3);
  stbi_image_free(p);
  return img;
}

ImageU8 load_rgb(const std::string& path) {
  if (path.find("::") != std::string::npos) return decode_rgb(read_bytes(path));
  int w = 0, h = 0, c = 0;
  unsigned char* p = stbi_load(path.c_str(), &w, &h, &c, 3);
  if (!p) throw std::runtime_error("cannot read image: " + path);
  ImageU8 img;
  img.width = w;
  img.height = h;
  img.channels = 3;
  img.data.assign(p, p + static_cast<size_t>(w) * h * 3);
  stbi_image_free(p);
  return img;
}

void save_png(const std::string& path, const ImageU8& img) {
  if (!stbi_write_png(path.c_str(), img.width, img.height, img.channels, img.data.data(),
                      img.width * img.channels))
    throw std::runtime_error("cannot write image: " + path);
}

void preprocess_bilinear_chw(const ImageU8& img, int out_w, int out_h, float* out) {
  const double sx = static_cast<double>(img.width) / out_w;
  const double sy = static_cast<double>(img.height) / out_h;
  // Precompute horizontal taps once per output column.
  std::vector<int> x0(out_w), x1(out_w);
  std::vector<float> fx(out_w);
  for (int x = 0; x < out_w; ++x) {
    double s = (x + 0.5) * sx - 0.5;
    s = std::max(0.0, s);
    int i0 = static_cast<int>(std::floor(s));
    i0 = std::min(i0, img.width - 1);
    x0[x] = i0;
    x1[x] = std::min(i0 + 1, img.width - 1);
    fx[x] = static_cast<float>(s - i0);
  }
  const size_t plane = static_cast<size_t>(out_w) * out_h;
  constexpr float kInv255 = 1.0f / 255.0f;
  for (int y = 0; y < out_h; ++y) {
    double s = (y + 0.5) * sy - 0.5;
    s = std::max(0.0, s);
    int j0 = std::min(static_cast<int>(std::floor(s)), img.height - 1);
    const int j1 = std::min(j0 + 1, img.height - 1);
    const float fy = static_cast<float>(s - j0);
    const uint8_t* r0 = img.px(0, j0);
    const uint8_t* r1 = img.px(0, j1);
    for (int x = 0; x < out_w; ++x) {
      const uint8_t* a = r0 + 3 * x0[x];
      const uint8_t* b = r0 + 3 * x1[x];
      const uint8_t* c = r1 + 3 * x0[x];
      const uint8_t* d = r1 + 3 * x1[x];
      const float wx = fx[x];
      for (int ch = 0; ch < 3; ++ch) {
        const float top = a[ch] + (b[ch] - a[ch]) * wx;
        const float bot = c[ch] + (d[ch] - c[ch]) * wx;
        out[ch * plane + static_cast<size_t>(y) * out_w + x] = (top + (bot - top) * fy) * kInv255;
      }
    }
  }
}

}  // namespace rt3d
