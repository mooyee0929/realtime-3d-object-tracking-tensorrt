// Minimal RGB image type, file I/O (stb) and the detector's preprocessing.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace rt3d {

struct ImageU8 {
  int width = 0, height = 0, channels = 3;
  std::vector<uint8_t> data;  // interleaved, row-major
  uint8_t* px(int x, int y) { return data.data() + (static_cast<size_t>(y) * width + x) * channels; }
  const uint8_t* px(int x, int y) const {
    return data.data() + (static_cast<size_t>(y) * width + x) * channels;
  }
};

// Loads any format stb_image supports as 3-channel RGB. Throws std::runtime_error on failure.
// `path` may name a member of a zip archive as "<archive.zip>::<member>" (read with
// `unzip -p`), so datasets can stay packed on file-count-limited filesystems.
ImageU8 load_rgb(const std::string& path);
ImageU8 decode_rgb(const std::vector<uint8_t>& encoded);
// Raw bytes of a file or of a "<archive.zip>::<member>" entry.
std::vector<uint8_t> read_bytes(const std::string& path);
void save_png(const std::string& path, const ImageU8& img);

// Detector preprocessing: bilinear resize (half-pixel centres, edge clamp, no antialiasing,
// same sampling grid as cv2.INTER_LINEAR), scale to [0, 1], HWC RGB -> CHW float.
// `out` must hold 3 * out_h * out_w floats.
void preprocess_bilinear_chw(const ImageU8& img, int out_w, int out_h, float* out);

}  // namespace rt3d
