// Calibrated range-model covariances and product-of-Gaussians fusion (rt3d/meas_model.hpp).
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdio>
#include <fstream>

#include "rt3d/meas_model.hpp"

using namespace rt3d;
using Catch::Approx;

TEST_CASE("meas model: range covariance is ray-aligned and grows as Z^4 along the ray") {
  RangeCovModel r;
  r.theta = {std::log(0.5), std::log(0.01), std::log(0.1), -30};
  const Eigen::Matrix2d c = r.cov({10.0, 0.0});  // straight ahead: along = x
  CHECK(c(0, 0) == Approx(0.25 + 1e-4 * 1e4));
  CHECK(c(1, 1) == Approx(0.01));
  CHECK(c(0, 1) == Approx(0.0).margin(1e-12));
  const Eigen::Matrix2d d = r.cov({0.0, 20.0}, 2.0);  // to the left: along = y, scaled x2
  CHECK(d(1, 1) == Approx(2 * (0.25 + 1e-4 * 160000)));
  CHECK(d(0, 0) == Approx(2 * 0.01));
}

TEST_CASE("meas model: product fusion weights each estimate by its information") {
  LiftedPoint a{{10.0, 0.0}, Eigen::Matrix2d::Identity()};
  LiftedPoint b{{12.0, 0.0}, 3.0 * Eigen::Matrix2d::Identity()};
  const LiftedPoint f = product_fuse(a, b);
  CHECK(f.ground.x() == Approx(10.5));  // (10/1 + 12/3) / (1 + 1/3)
  CHECK(f.cov(0, 0) == Approx(0.75));
}

TEST_CASE("meas model: file loads, and the measurement follows the late-fusion decision") {
  const std::string path = "test_meas_model.txt";
  {
    std::ofstream f(path);
    f << "# test\nproduct_fusion 1\n"
         "car depth theta -0.7 -6 -2 -4\ncar camera theta 0 -3 -2 -4\ncar camera_all theta 0 -3 -2 -4\n"
         "car depth scale 1 2 3\ncar camera scale 1 1 1\ncar fused scale 0.5 0.5 0.5\n";
  }
  const MeasModel m = load_meas_model(path);
  std::remove(path.c_str());
  CHECK(m.group[0].depth_scale[2] == Approx(3.0));
  CHECK(m.group[0].fused_scale[0] == Approx(0.5));
  const LiftedPoint depth{{15.0, 0.0}, Eigen::Matrix2d::Identity()};
  const LiftedPoint cam{{17.0, 0.0}, Eigen::Matrix2d::Identity()};
  // Accepted depth: fused point lies between the two, closer to the (tighter) depth estimate.
  const auto f = calibrated_measurement(depth, true, cam, 0, m);
  REQUIRE(f);
  CHECK(f->ground.x() > 15.0);
  CHECK(f->ground.x() < 16.0);
  // Rejected depth: the height-prior point with its calibrated covariance.
  const auto c = calibrated_measurement(depth, false, cam, 0, m);
  REQUIRE(c);
  CHECK(c->ground.x() == Approx(17.0));
  CHECK(c->cov(0, 0) == Approx(m.group[0].camera.cov({17.0, 0.0})(0, 0)));
  CHECK_FALSE(calibrated_measurement(std::nullopt, false, std::nullopt, 0, m));
}
