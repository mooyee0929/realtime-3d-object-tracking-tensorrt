#include "rt3d/lifting.hpp"

#include <cmath>

namespace rt3d {

Eigen::Matrix3d PinholeCamera::level_from_camera() const {
  // Camera forward (0,0,1) maps to (0, sin p, cos p): tilted down by `pitch`.
  const double c = std::cos(pitch), s = std::sin(pitch);
  Eigen::Matrix3d R;
  R << 1, 0, 0, 0, c, s, 0, -s, c;
  return R;
}

std::optional<Eigen::Vector2d> PinholeCamera::project(const Eigen::Vector3d& p) const {
  if (p.z() <= 1e-6) return std::nullopt;
  return Eigen::Vector2d(fx * p.x() / p.z() + cx, fy * p.y() / p.z() + cy);
}

Eigen::Vector3d ground_to_camera(const PinholeCamera& cam, const Eigen::Vector2d& g) {
  // Level frame: x right = -y_ego, y down = camera height, z forward = x_ego.
  const Eigen::Vector3d p_level(-g.y(), cam.height_above_ground, g.x());
  return cam.level_from_camera().transpose() * p_level;
}

Eigen::Vector3d camera_to_ego(const PinholeCamera& cam, const Eigen::Vector3d& p_cam) {
  const Eigen::Vector3d l = cam.level_from_camera() * p_cam;
  return Eigen::Vector3d(l.z(), -l.x(), cam.height_above_ground - l.y());
}

namespace {
std::optional<Eigen::Vector2d> ray_ground(const PinholeCamera& cam, double u, double v) {
  const Eigen::Vector3d d_cam((u - cam.cx) / cam.fx, (v - cam.cy) / cam.fy, 1.0);
  const Eigen::Vector3d d = cam.level_from_camera() * d_cam;
  if (d.y() <= 1e-9) return std::nullopt;  // at or above the horizon
  const double t = cam.height_above_ground / d.y();
  const Eigen::Vector3d p = t * d;
  if (p.z() <= 0) return std::nullopt;
  return Eigen::Vector2d(p.z(), -p.x());
}
}  // namespace

std::optional<LiftedPoint> lift_ground_pixel(const PinholeCamera& cam, const Eigen::Vector2d& uv,
                                             double su, double sv, double max_range) {
  const auto g = ray_ground(cam, uv.x(), uv.y());
  if (!g || g->norm() > max_range) return std::nullopt;
  // Central differences; step small relative to a pixel but large relative to round-off.
  const double h = 0.25;
  const auto gu0 = ray_ground(cam, uv.x() - h, uv.y()), gu1 = ray_ground(cam, uv.x() + h, uv.y());
  const auto gv0 = ray_ground(cam, uv.x(), uv.y() - h), gv1 = ray_ground(cam, uv.x(), uv.y() + h);
  if (!gu0 || !gu1 || !gv0 || !gv1) return std::nullopt;  // too close to the horizon
  Eigen::Matrix2d J;
  J.col(0) = (*gu1 - *gu0) / (2 * h);
  J.col(1) = (*gv1 - *gv0) / (2 * h);
  Eigen::Matrix2d S = Eigen::Matrix2d::Zero();
  S(0, 0) = su * su;
  S(1, 1) = sv * sv;
  return LiftedPoint{*g, J * S * J.transpose()};
}

std::optional<LiftedPoint> lift_box(const PinholeCamera& cam, double x1, double /*y1*/, double x2,
                                    double y2, double pixel_std, double center_offset,
                                    double max_range) {
  auto lp = lift_ground_pixel(cam, Eigen::Vector2d(0.5 * (x1 + x2), y2), pixel_std, pixel_std,
                              max_range);
  if (!lp) return std::nullopt;
  const double r = lp->ground.norm();
  if (r > 1e-6 && center_offset != 0.0) lp->ground *= (r + center_offset) / r;
  return lp;
}

}  // namespace rt3d
