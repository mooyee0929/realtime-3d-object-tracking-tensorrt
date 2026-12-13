#include "rt3d/depth_map.hpp"

#include <Eigen/Dense>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace rt3d {

DepthSequence::DepthSequence(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open depth file " + path);
  char magic[8];
  int32_t hdr[6];
  f.read(magic, 8);
  f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
  if (!f || std::memcmp(magic, "RT3DDEP1", 8) != 0)
    throw std::runtime_error("not an RT3DDEP1 depth file: " + path);
  n_ = hdr[0];
  h_ = hdr[1];
  w_ = hdr[2];
  step_ = hdr[3];
  if (n_ <= 0 || h_ <= 0 || w_ <= 0 || step_ <= 0 || hdr[4] <= 0)
    throw std::runtime_error("bad depth header in " + path);
  inv_scale_ = 1.0 / hdr[4];
  gh_ = (h_ + step_ - 1) / step_;
  gw_ = (w_ + step_ - 1) / step_;
  data_.resize(static_cast<size_t>(n_) * gh_ * gw_);
  f.read(reinterpret_cast<char*>(data_.data()),
         static_cast<std::streamsize>(data_.size() * sizeof(uint16_t)));
  if (!f) throw std::runtime_error("truncated depth file " + path);
}

double DepthSequence::depth(int f, int gy, int gx) const {
  return data_[(static_cast<size_t>(f) * gh_ + gy) * gw_ + gx] * inv_scale_;
}

std::vector<ImagePoint> DepthSequence::points(int f, const LidarCalib& calib, double min_depth,
                                              double max_depth) const {
  if (f < 0 || f >= n_) return {};
  const Eigen::Matrix3d K = calib.P2.leftCols<3>();
  const Eigen::Vector3d t = K.inverse() * calib.P2.col(3);
  const double fx = K(0, 0), fy = K(1, 1), cx = K(0, 2), cy = K(1, 2);
  std::vector<ImagePoint> out;
  out.reserve(static_cast<size_t>(gh_) * gw_ / 2);
  for (int gy = 0; gy < gh_; ++gy) {
    const double v = static_cast<double>(gy) * step_;
    for (int gx = 0; gx < gw_; ++gx) {
      const double z = depth(f, gy, gx);
      if (z < min_depth || z > max_depth) continue;
      const double u = static_cast<double>(gx) * step_;
      const Eigen::Vector3d cam2((u - cx) * z / fx, (v - cy) * z / fy, z);
      out.push_back({cam2 - t, u, v});
    }
  }
  return out;
}

}  // namespace rt3d
