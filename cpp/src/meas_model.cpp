#include "rt3d/meas_model.hpp"

#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace rt3d {

Eigen::Matrix2d RangeCovModel::cov(const Eigen::Vector2d& p, double scale) const {
  const double r = std::max(p.norm(), 1e-6);
  const Eigen::Vector2d d = p / r;
  const double va = scale * (std::exp(2 * theta[0]) + std::exp(2 * theta[1]) * std::pow(r, 4));
  const double vc = scale * (std::exp(2 * theta[2]) + std::exp(2 * theta[3]) * r * r);
  Eigen::Matrix2d c;
  c(0, 0) = va * d.x() * d.x() + vc * d.y() * d.y();
  c(0, 1) = c(1, 0) = (va - vc) * d.x() * d.y();
  c(1, 1) = va * d.y() * d.y() + vc * d.x() * d.x();
  return c;
}

int range_bin(double r) { return r < 20.0 ? 0 : (r < 40.0 ? 1 : 2); }

MeasModel load_meas_model(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open measurement model " + path);
  MeasModel m;
  std::string line;
  int n = 0;
  while (std::getline(f, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream s(line);
    std::string g, what, kind;
    s >> g;
    if (g == "product_fusion") {
      int v = 1;
      s >> v;
      m.product_fusion = v != 0;
      continue;
    }
    s >> what >> kind;
    if (g != "car" && g != "ped") throw std::runtime_error("meas model: bad group " + g);
    MeasGroupModel& gm = m.group[g == "car" ? 0 : 1];
    if (kind == "theta") {
      RangeCovModel* r = what == "depth" ? &gm.depth : what == "camera" ? &gm.camera
                         : what == "camera_all" ? &gm.camera_all : nullptr;
      if (!r) throw std::runtime_error("meas model: bad source " + what);
      for (double& t : r->theta) s >> t;
    } else if (kind == "scale") {
      std::array<double, 3>* a = what == "depth" ? &gm.depth_scale : what == "camera" ? &gm.camera_scale
                                 : what == "fused" ? &gm.fused_scale : nullptr;
      if (!a) throw std::runtime_error("meas model: bad source " + what);
      for (double& v : *a) s >> v;
    } else {
      throw std::runtime_error("meas model: bad record " + line);
    }
    if (!s) throw std::runtime_error("meas model: short record " + line);
    ++n;
  }
  if (n == 0) throw std::runtime_error("meas model: no records in " + path);
  return m;
}

LiftedPoint product_fuse(const LiftedPoint& a, const LiftedPoint& b) {
  const Eigen::Matrix2d ia = a.cov.inverse(), ib = b.cov.inverse();
  LiftedPoint out;
  out.cov = (ia + ib).inverse();
  out.ground = out.cov * (ia * a.ground + ib * b.ground);
  return out;
}

std::optional<LiftedPoint> calibrated_measurement(const std::optional<LiftedPoint>& depth,
                                                  bool used_depth,
                                                  const std::optional<LiftedPoint>& camera,
                                                  int cls, const MeasModel& m) {
  const MeasGroupModel& g = m.group[cls == 0 ? 0 : 1];
  if (used_depth && depth) {
    LiftedPoint d{depth->ground, {}};
    d.cov = g.depth.cov(d.ground, g.depth_scale[range_bin(d.ground.norm())]);
    if (!m.product_fusion || !camera) return d;
    LiftedPoint c{camera->ground, g.camera_all.cov(camera->ground)};
    LiftedPoint f = product_fuse(d, c);
    f.cov *= g.fused_scale[range_bin(f.ground.norm())];
    return f;
  }
  if (!camera) return std::nullopt;
  LiftedPoint c{camera->ground, {}};
  c.cov = g.camera.cov(c.ground, g.camera_scale[range_bin(c.ground.norm())]);
  return c;
}

}  // namespace rt3d
