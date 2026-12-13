#include "rt3d/bev_render.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdlib>

namespace rt3d {

Rgb id_color(int id) {
  // Golden-ratio hue walk -> visually distinct colours per id.
  const double h = std::fmod(id * 0.61803398875, 1.0) * 6.0;
  const int i = static_cast<int>(h);
  const double f = h - i, s = 0.75, v = 1.0;
  const double p = v * (1 - s), q = v * (1 - s * f), t = v * (1 - s * (1 - f));
  double r, g, b;
  switch (i % 6) {
    case 0: r = v, g = t, b = p; break;
    case 1: r = q, g = v, b = p; break;
    case 2: r = p, g = v, b = t; break;
    case 3: r = p, g = q, b = v; break;
    case 4: r = t, g = p, b = v; break;
    default: r = v, g = p, b = q; break;
  }
  return {static_cast<uint8_t>(r * 255), static_cast<uint8_t>(g * 255),
          static_cast<uint8_t>(b * 255)};
}

namespace {
void put(ImageU8& img, int x, int y, Rgb c) {
  if (x < 0 || y < 0 || x >= img.width || y >= img.height) return;
  uint8_t* p = img.px(x, y);
  p[0] = c.r;
  p[1] = c.g;
  p[2] = c.b;
}

// 3x5 glyphs, row-major, 3 bits per row (MSB = left column).
const std::map<char, std::array<uint8_t, 5>>& font() {
  static const std::map<char, std::array<uint8_t, 5>> f = {
      {'0', {7, 5, 5, 5, 7}}, {'1', {2, 6, 2, 2, 7}}, {'2', {7, 1, 7, 4, 7}},
      {'3', {7, 1, 7, 1, 7}}, {'4', {5, 5, 7, 1, 1}}, {'5', {7, 4, 7, 1, 7}},
      {'6', {7, 4, 7, 5, 7}}, {'7', {7, 1, 1, 1, 1}}, {'8', {7, 5, 7, 5, 7}},
      {'9', {7, 5, 7, 1, 7}}, {'A', {2, 5, 7, 5, 5}}, {'B', {6, 5, 6, 5, 6}},
      {'C', {7, 4, 4, 4, 7}}, {'D', {6, 5, 5, 5, 6}}, {'E', {7, 4, 6, 4, 7}},
      {'F', {7, 4, 6, 4, 4}}, {'G', {7, 4, 5, 5, 7}}, {'H', {5, 5, 7, 5, 5}},
      {'I', {7, 2, 2, 2, 7}}, {'J', {1, 1, 1, 5, 7}}, {'K', {5, 5, 6, 5, 5}},
      {'L', {4, 4, 4, 4, 7}}, {'M', {5, 7, 7, 5, 5}}, {'N', {6, 5, 5, 5, 5}},
      {'O', {7, 5, 5, 5, 7}}, {'P', {7, 5, 7, 4, 4}}, {'Q', {7, 5, 5, 7, 1}},
      {'R', {7, 5, 6, 5, 5}}, {'S', {7, 4, 7, 1, 7}}, {'T', {7, 2, 2, 2, 2}},
      {'U', {5, 5, 5, 5, 7}}, {'V', {5, 5, 5, 5, 2}}, {'W', {5, 5, 7, 7, 5}},
      {'X', {5, 5, 2, 5, 5}}, {'Y', {5, 5, 2, 2, 2}}, {'Z', {7, 1, 2, 4, 7}},
      {' ', {0, 0, 0, 0, 0}}, {'.', {0, 0, 0, 0, 2}}, {':', {0, 2, 0, 2, 0}},
      {'/', {1, 1, 2, 4, 4}}, {'-', {0, 0, 7, 0, 0}}, {'%', {5, 1, 2, 4, 5}}};
  return f;
}
}  // namespace

void fill(ImageU8& img, Rgb c) {
  for (int y = 0; y < img.height; ++y)
    for (int x = 0; x < img.width; ++x) put(img, x, y, c);
}

void draw_rect(ImageU8& img, int x1, int y1, int x2, int y2, Rgb c, int t) {
  for (int k = 0; k < t; ++k) {
    for (int x = x1; x <= x2; ++x) {
      put(img, x, y1 + k, c);
      put(img, x, y2 - k, c);
    }
    for (int y = y1; y <= y2; ++y) {
      put(img, x1 + k, y, c);
      put(img, x2 - k, y, c);
    }
  }
}

void draw_disc(ImageU8& img, int cx, int cy, int r, Rgb c) {
  for (int dy = -r; dy <= r; ++dy)
    for (int dx = -r; dx <= r; ++dx)
      if (dx * dx + dy * dy <= r * r) put(img, cx + dx, cy + dy, c);
}

void draw_line(ImageU8& img, int x0, int y0, int x1, int y1, Rgb c) {
  const int dx = std::abs(x1 - x0), dy = -std::abs(y1 - y0);
  const int sx = x0 < x1 ? 1 : -1, sy = y0 < y1 ? 1 : -1;
  int err = dx + dy;
  for (int guard = 0; guard < 100000; ++guard) {
    put(img, x0, y0, c);
    if (x0 == x1 && y0 == y1) break;
    const int e2 = 2 * err;
    if (e2 >= dy) {
      err += dy;
      x0 += sx;
    }
    if (e2 <= dx) {
      err += dx;
      y0 += sy;
    }
  }
}

void draw_text(ImageU8& img, int x, int y, const std::string& text, Rgb c, int scale) {
  const auto& f = font();
  int cx = x;
  for (char ch : text) {
    const auto it = f.find(static_cast<char>(std::toupper(static_cast<unsigned char>(ch))));
    if (it != f.end()) {
      for (int r = 0; r < 5; ++r)
        for (int col = 0; col < 3; ++col)
          if (it->second[r] & (4 >> col))
            for (int sy = 0; sy < scale; ++sy)
              for (int sx = 0; sx < scale; ++sx)
                put(img, cx + col * scale + sx, y + r * scale + sy, c);
    }
    cx += 4 * scale;
  }
}

ImageU8 resize_nearest(const ImageU8& img, int w, int h) {
  ImageU8 out;
  out.width = w;
  out.height = h;
  out.data.resize(static_cast<size_t>(w) * h * 3);
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) {
      const int sx = std::min(img.width - 1, x * img.width / w);
      const int sy = std::min(img.height - 1, y * img.height / h);
      std::copy_n(img.px(sx, sy), 3, out.px(x, y));
    }
  return out;
}

ImageU8 hconcat(const ImageU8& a, const ImageU8& b) {
  ImageU8 out;
  out.width = a.width + b.width;
  out.height = std::max(a.height, b.height);
  out.data.assign(static_cast<size_t>(out.width) * out.height * 3, 0);
  for (int y = 0; y < a.height; ++y) std::copy_n(a.px(0, y), 3 * a.width, out.px(0, y));
  for (int y = 0; y < b.height; ++y) std::copy_n(b.px(0, y), 3 * b.width, out.px(a.width, y));
  return out;
}

Eigen::Vector2i BevRenderer::to_px(const Eigen::Vector2d& e) const {
  // Ego at bottom centre; x forward = up, y left = left.
  const double s = size_ / range_;
  return {static_cast<int>(size_ / 2 - e.y() * s), static_cast<int>(size_ - 1 - e.x() * s)};
}

ImageU8 BevRenderer::render(const std::vector<TrackState>& tracks, const Pose2& pose) {
  ImageU8 img;
  img.width = img.height = size_;
  img.data.assign(static_cast<size_t>(size_) * size_ * 3, 0);
  fill(img, {20, 20, 24});
  // 10 m range rings.
  for (int r = 10; r <= static_cast<int>(range_); r += 10)
    for (int a = 0; a < 720; ++a) {
      const double th = a * M_PI / 360.0;
      const auto p = to_px({r * std::cos(th), r * std::sin(th)});
      put(img, p.x(), p.y(), {60, 60, 70});
    }
  for (const auto& t : tracks) {
    auto& trail = trails_[t.id];
    trail.push_back(t.pos);
    if (trail.size() > 30) trail.erase(trail.begin());
  }
  for (const auto& t : tracks) {
    const Rgb c = id_color(t.id);
    const auto& trail = trails_[t.id];
    for (size_t k = 1; k < trail.size(); ++k) {
      const auto a = to_px(pose.apply_inverse(trail[k - 1]));
      const auto b = to_px(pose.apply_inverse(trail[k]));
      draw_line(img, a.x(), a.y(), b.x(), b.y(), c);
    }
    const auto p = to_px(pose.apply_inverse(t.pos));
    draw_disc(img, p.x(), p.y(), 4, c);
    draw_text(img, p.x() + 6, p.y() - 6, std::to_string(t.id), c, 2);
  }
  const auto ego = to_px({0, 0});
  draw_rect(img, ego.x() - 4, ego.y() - 10, ego.x() + 4, ego.y(), {255, 255, 255}, 2);
  return img;
}

}  // namespace rt3d
