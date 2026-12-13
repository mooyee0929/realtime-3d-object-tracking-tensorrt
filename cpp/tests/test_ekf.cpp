#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <random>

#include "rt3d/ekf.hpp"

using namespace rt3d;

namespace {
Eigen::MatrixXd numeric_jacobian(MotionModel m, const Eigen::VectorXd& x, double dt) {
  const double h = 1e-6;
  Eigen::MatrixXd J(x.size(), x.size());
  for (int k = 0; k < x.size(); ++k) {
    Eigen::VectorXd a = x, b = x;
    a(k) -= h;
    b(k) += h;
    Eigen::VectorXd d = Ekf::transition(m, b, dt) - Ekf::transition(m, a, dt);
    if (m == MotionModel::CTRV) d(3) = wrap_angle(d(3));
    J.col(k) = d / (2 * h);
  }
  return J;
}
}  // namespace

TEST_CASE("ekf: CTRV Jacobian matches finite differences") {
  for (double w : {0.4, -0.7, 1e-6, 0.0}) {
    Eigen::VectorXd x(5);
    x << 3.0, -2.0, 8.0, 0.6, w;
    const double dt = 0.1;
    const Eigen::MatrixXd Ja = Ekf::transition_jacobian(MotionModel::CTRV, x, dt);
    const Eigen::MatrixXd Jn = numeric_jacobian(MotionModel::CTRV, x, dt);
    INFO("w = " << w << "\n" << Ja << "\n\n" << Jn);
    REQUIRE((Ja - Jn).cwiseAbs().maxCoeff() < 1e-5);
  }
}

TEST_CASE("ekf: CTRV transition is continuous at zero yaw rate") {
  Eigen::VectorXd a(5), b(5);
  a << 0, 0, 10, 0.3, 0.0;
  b << 0, 0, 10, 0.3, 2e-4;
  const auto ya = Ekf::transition(MotionModel::CTRV, a, 0.1);
  const auto yb = Ekf::transition(MotionModel::CTRV, b, 0.1);
  REQUIRE((ya.head<2>() - yb.head<2>()).norm() < 1e-4);
}

TEST_CASE("ekf: CV filter recovers velocity and is consistent (NEES)") {
  // Truth follows exactly the filter's process model (white-noise acceleration), so the
  // normalized estimation error squared must average to the state dimension.
  std::mt19937 rng(1);
  std::normal_distribution<double> n(0, 0.3), unit(0, 1);
  const double dt = 0.1;
  const EkfNoise noise{1.0, 0.5, 10.0, 1.0};
  Eigen::Matrix2d R = 0.09 * Eigen::Matrix2d::Identity();
  double nees_sum = 0;
  int nees_n = 0;
  const int runs = 300;
  for (int r = 0; r < runs; ++r) {
    Eigen::Vector4d x = Eigen::Vector4d::Zero();
    Ekf f(MotionModel::ConstantVelocity, x.head<2>() + Eigen::Vector2d(n(rng), n(rng)), R, noise);
    // Prior on velocity is N(0, 10^2): draw the true velocity from it for a consistent start.
    x(2) = 10.0 * unit(rng);
    x(3) = 10.0 * unit(rng);
    // Q = G G^T sigma_a^2 is singular, so sample the acceleration itself.
    Eigen::Matrix<double, 4, 2> G;
    G << 0.5 * dt * dt, 0, 0, 0.5 * dt * dt, dt, 0, 0, dt;
    const Eigen::MatrixXd F = Ekf::transition_jacobian(MotionModel::ConstantVelocity, x, dt);
    for (int k = 1; k <= 50; ++k) {
      const Eigen::Vector2d a(noise.accel_std * unit(rng), noise.accel_std * unit(rng));
      x = F * x + G * a;
      f.predict(dt);
      f.update(x.head<2>() + Eigen::Vector2d(n(rng), n(rng)), R);
    }
    const Eigen::Vector4d err = f.state() - x;
    if (r == 0) REQUIRE((f.velocity() - x.tail<2>()).norm() < 1.5);
    nees_sum += err.dot(f.covariance().ldlt().solve(err));
    ++nees_n;
  }
  // Mean NEES of a consistent 4-state filter is 4; the 99% band for 300 runs is ~[3.6, 4.45].
  const double nees = nees_sum / nees_n;
  INFO("mean NEES " << nees);
  REQUIRE(nees > 3.55);
  REQUIRE(nees < 4.5);
}

TEST_CASE("ekf: CTRV tracks a turning target better than CV") {
  std::mt19937 rng(3);
  std::normal_distribution<double> n(0, 0.2);
  const double dt = 0.1, v = 8.0, w = 0.5;
  Eigen::Matrix2d R = 0.04 * Eigen::Matrix2d::Identity();
  auto run = [&](MotionModel m) {
    std::mt19937 local(rng());
    double x = 0, y = 0, yaw = 0;
    Ekf f(m, {0, 0}, R, EkfNoise{1.0, 0.3, 10.0, 1.0});
    if (m == MotionModel::CTRV) f.set_speed_heading(v, 0.0, 4.0, 0.1);
    double se = 0;
    int cnt = 0;
    for (int k = 1; k <= 120; ++k) {
      x += v / w * (std::sin(yaw + w * dt) - std::sin(yaw));
      y += v / w * (-std::cos(yaw + w * dt) + std::cos(yaw));
      yaw += w * dt;
      f.predict(dt);
      if (k > 20) {  // score the one-step prediction after convergence
        se += (f.position() - Eigen::Vector2d(x, y)).squaredNorm();
        ++cnt;
      }
      f.update(Eigen::Vector2d(x + n(local), y + n(local)), R);
    }
    return std::sqrt(se / cnt);
  };
  const double rmse_cv = run(MotionModel::ConstantVelocity);
  const double rmse_ctrv = run(MotionModel::CTRV);
  INFO("prediction RMSE cv=" << rmse_cv << " ctrv=" << rmse_ctrv);
  REQUIRE(rmse_ctrv < rmse_cv);
}

TEST_CASE("ekf: Mahalanobis distance matches the closed form") {
  Ekf f(MotionModel::ConstantVelocity, {1, 2}, Eigen::Matrix2d::Identity());
  Eigen::Matrix2d R = Eigen::Matrix2d::Identity();
  // S = P_pos + R = 2 I, y = (2, 0) -> d^2 = 4 / 2 = 2.
  REQUIRE(f.mahalanobis2({3, 2}, R) == Catch::Approx(2.0));
}

TEST_CASE("ekf: wrap_angle") {
  REQUIRE(wrap_angle(3 * M_PI) == Catch::Approx(-M_PI).margin(1e-12));
  REQUIRE(wrap_angle(-0.5) == Catch::Approx(-0.5));
  REQUIRE(wrap_angle(2 * M_PI + 0.1) == Catch::Approx(0.1));
}
