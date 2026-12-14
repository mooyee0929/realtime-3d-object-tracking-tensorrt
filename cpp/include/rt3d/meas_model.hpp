// Calibrated measurement noise for camera-only depth lifting, and product-of-Gaussians fusion of
// the depth (stereo / monocular) estimate with the height-prior estimate.
//
// Ported from the DispCov pilot (branch pilot/dispcov, PILOT.md, variant "F2cal"): every
// source gets a ray-aligned range model
//   sigma_along^2  = exp(2 t0) + exp(2 t1) Z^4,   sigma_across^2 = exp(2 t2) + exp(2 t3) Z^2
// (Z = BEV range of the estimate), fitted by Gaussian maximum likelihood, then a split-conformal
// scale per range bin (< 20, 20-40, >= 40 m) so that 90% of the squared Mahalanobis errors fall
// inside the chi2(2) 90% quantile. When the late-fusion check accepts the depth estimate, it is
// fused with the height-prior estimate as a product of Gaussians (and the fused covariance gets
// its own conformal scale); otherwise the height-prior estimate keeps its calibrated covariance.
// The parameters are fitted offline by scripts/fit_meas_model.py.
#pragma once

#include <Eigen/Core>
#include <array>
#include <optional>
#include <string>

#include "rt3d/lifting.hpp"

namespace rt3d {

struct RangeCovModel {
  std::array<double, 4> theta{0, -20, 0, -20};  // log-std parameters t0..t3
  // Ray-aligned covariance at BEV position p (ego frame); `scale` multiplies both variances.
  Eigen::Matrix2d cov(const Eigen::Vector2d& p, double scale = 1.0) const;
};

struct MeasGroupModel {
  RangeCovModel depth;       // depth estimate, boxes where late fusion accepted it
  RangeCovModel camera;      // height prior, boxes where late fusion fell back to it
  RangeCovModel camera_all;  // height prior on every box (the second factor of the product)
  std::array<double, 3> depth_scale{1, 1, 1}, camera_scale{1, 1, 1}, fused_scale{1, 1, 1};
};

struct MeasModel {
  std::array<MeasGroupModel, 2> group;  // 0: car, 1: pedestrian and cyclist
  bool product_fusion = true;
};

// Text format, one record per line ("#" comments):
//   <car|ped> <depth|camera|camera_all> theta t0 t1 t2 t3
//   <car|ped> <depth|camera|fused> scale s0 s1 s2
//   product_fusion 0|1
MeasModel load_meas_model(const std::string& path);

int range_bin(double r);  // 0: < 20 m, 1: 20-40 m, 2: >= 40 m

// Product of two Gaussians (information-form fusion).
LiftedPoint product_fuse(const LiftedPoint& a, const LiftedPoint& b);

// The measurement handed to the tracker. `depth` is the depth-cluster estimate, `used_depth`
// whether late fusion accepted it, `camera` the height-prior estimate (class 0 = car).
std::optional<LiftedPoint> calibrated_measurement(const std::optional<LiftedPoint>& depth,
                                                  bool used_depth,
                                                  const std::optional<LiftedPoint>& camera,
                                                  int cls, const MeasModel& m);

}  // namespace rt3d
