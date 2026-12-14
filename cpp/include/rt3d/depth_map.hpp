// Dense depth maps (stereo or monocular network, written by `python -m rt3d.depth_maps`) as an
// alternative point source to the Velodyne scan: every depth pixel becomes an ImagePoint, so the
// LiDAR box lifting (lift_box_lidar, late_fusion) runs unchanged on "pseudo-LiDAR".
//
// File <dir>/<seq>.u16: 32-byte header (b"RT3DDEP1", int32 n_frames, height, width, step,
// scale_per_m, reserved), then per frame ceil(h/step) x ceil(w/step) uint16 depth * scale_per_m
// sampled at pixel (step*i, step*j) of image_02; 0 = no depth. Depth is the z coordinate in the
// left colour camera (camera 2) frame.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "rt3d/lidar.hpp"

namespace rt3d {

class DepthSequence {
 public:
  explicit DepthSequence(const std::string& path);
  int frames() const { return n_; }
  int width() const { return w_; }
  int height() const { return h_; }
  int step() const { return step_; }
  // Depth [m] at grid cell (gy, gx) of frame `f` (0 = no depth).
  double depth(int f, int gy, int gx) const;
  // Back-projects frame `f` into rectified camera-0 coordinates (the frame the Velodyne points
  // and the labels use): X_cam2 = z K^-1 [u v 1]^T, X_rect = X_cam2 - K^-1 P2[:, 3].
  // Keeps depths in [min_depth, max_depth].
  std::vector<ImagePoint> points(int f, const LidarCalib& calib, double min_depth = 1.0,
                                 double max_depth = 80.0) const;

 private:
  int n_ = 0, h_ = 0, w_ = 0, step_ = 1, gh_ = 0, gw_ = 0;
  double inv_scale_ = 0.01;
  std::vector<uint16_t> data_;
};

}  // namespace rt3d
