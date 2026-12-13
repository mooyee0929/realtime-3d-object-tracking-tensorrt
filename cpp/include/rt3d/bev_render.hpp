// Software rendering for the demo: bird's-eye-view panel with track trails, 2-D boxes on the
// camera frame, side-by-side composition and a tiny bitmap font for the latency overlay.
#pragma once

#include <Eigen/Dense>
#include <map>
#include <string>
#include <vector>

#include "rt3d/image.hpp"
#include "rt3d/postprocess.hpp"
#include "rt3d/tracker.hpp"

namespace rt3d {

struct Rgb {
  uint8_t r, g, b;
};
Rgb id_color(int id);

void fill(ImageU8& img, Rgb c);
void draw_rect(ImageU8& img, int x1, int y1, int x2, int y2, Rgb c, int thickness = 2);
void draw_disc(ImageU8& img, int cx, int cy, int radius, Rgb c);
void draw_line(ImageU8& img, int x0, int y0, int x1, int y1, Rgb c);
// Upper-case letters, digits and " .:/-%" in a 3x5 bitmap font scaled by `scale`.
void draw_text(ImageU8& img, int x, int y, const std::string& text, Rgb c, int scale = 3);
ImageU8 resize_nearest(const ImageU8& img, int w, int h);
ImageU8 hconcat(const ImageU8& a, const ImageU8& b);

class BevRenderer {
 public:
  BevRenderer(int size_px, double range_m) : size_(size_px), range_(range_m) {}
  // Draws tracks (world frame) in the current ego frame, with their recent history.
  ImageU8 render(const std::vector<TrackState>& tracks, const Pose2& world_from_ego);

 private:
  Eigen::Vector2i to_px(const Eigen::Vector2d& ego) const;
  int size_;
  double range_;
  std::map<int, std::vector<Eigen::Vector2d>> trails_;  // world-frame history per id
};

}  // namespace rt3d
