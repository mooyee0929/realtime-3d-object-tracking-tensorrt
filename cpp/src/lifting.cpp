#include "rt3d/lifting.hpp"

#include <algorithm>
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

namespace {
std::optional<Eigen::Vector2d> height_prior_point(const PinholeCamera& cam, double u, double vt,
                                                  double vb, double H) {
  const double h_px = vb - vt;
  if (h_px < 1.0) return std::nullopt;
  const double Z = cam.fy * H / h_px;
  const Eigen::Vector3d p(Z * (u - cam.cx) / cam.fx, Z * (0.5 * (vt + vb) - cam.cy) / cam.fy, Z);
  return camera_to_ego(cam, p).head<2>();
}
}  // namespace

std::optional<LiftedPoint> lift_box_height_prior(const PinholeCamera& cam, double x1, double y1,
                                                 double x2, double y2, double H, double H_std,
                                                 double pixel_std, double center_offset,
                                                 double max_range) {
  const double u = 0.5 * (x1 + x2);
  const auto g = height_prior_point(cam, u, y1, y2, H);
  if (!g || g->norm() > max_range) return std::nullopt;
  const Eigen::Vector4d x0(u, y1, y2, H);
  // Box centre u has noise pixel_std / sqrt(2) (mean of two edges).
  const Eigen::Vector4d sd(pixel_std / std::sqrt(2.0), pixel_std, pixel_std, H_std);
  Eigen::Matrix<double, 2, 4> J;
  for (int k = 0; k < 4; ++k) {
    Eigen::Vector4d a = x0, b = x0;
    const double h = k == 3 ? 0.01 : 0.25;
    a(k) -= h;
    b(k) += h;
    const auto ga = height_prior_point(cam, a(0), a(1), a(2), a(3));
    const auto gb = height_prior_point(cam, b(0), b(1), b(2), b(3));
    if (!ga || !gb) return std::nullopt;
    J.col(k) = (*gb - *ga) / (2 * h);
  }
  const Eigen::Matrix4d S = sd.cwiseAbs2().asDiagonal();
  LiftedPoint lp{*g, J * S * J.transpose()};
  const double r = lp.ground.norm();
  if (r > 1e-6 && center_offset != 0.0) lp.ground *= (r + center_offset) / r;
  return lp;
}

LiftedPoint fuse(const LiftedPoint& a, const LiftedPoint& b) {
  const Eigen::Matrix2d Ia = a.cov.inverse(), Ib = b.cov.inverse();
  const Eigen::Matrix2d S = (Ia + Ib).inverse();
  return {S * (Ia * a.ground + Ib * b.ground), S};
}

std::optional<LiftedPoint> lift_box_with(const PinholeCamera& cam, double x1, double y1, double x2,
                                         double y2, int cls, double pixel_std,
                                         const LiftParams& lp, double max_range) {
  const bool car = cls == 0;
  const double off = car ? lp.center_offset_car : lp.center_offset_ped;
  const double H = car ? lp.height_car : lp.height_ped;
  const double Hs = car ? lp.height_car_std : lp.height_ped_std;
  const double px = std::max(pixel_std, 0.5);  // never claim a perfect box
  auto ground = [&] { return lift_box(cam, x1, y1, x2, y2, px, off, max_range); };
  auto height = [&] {
    return lift_box_height_prior(cam, x1, y1, x2, y2, H, Hs, px, off, max_range);
  };
  switch (lp.method) {
    case LiftMethod::GroundPlane: return ground();
    case LiftMethod::HeightPrior: return height();
    case LiftMethod::Fused: {
      const auto g = ground();
      const auto h = height();
      if (g && h) return fuse(*g, *h);
      return g ? g : h;
    }
  }
  return std::nullopt;
}

}  // namespace rt3d
