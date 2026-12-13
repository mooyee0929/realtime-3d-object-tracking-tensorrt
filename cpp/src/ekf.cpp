#include "rt3d/ekf.hpp"

#include <cmath>

namespace rt3d {

namespace {
constexpr double kYawRateEps = 1e-4;

Eigen::MatrixXd observation_matrix(MotionModel model) {
  const int n = model == MotionModel::ConstantVelocity ? 4 : 5;
  Eigen::MatrixXd H = Eigen::MatrixXd::Zero(2, n);
  H(0, 0) = 1.0;
  H(1, 1) = 1.0;
  return H;
}
}  // namespace

double wrap_angle(double a) {
  a = std::fmod(a + M_PI, 2.0 * M_PI);
  if (a < 0) a += 2.0 * M_PI;
  return a - M_PI;
}

Ekf::Ekf(MotionModel model, const Eigen::Vector2d& pos, const Eigen::Matrix2d& pos_cov,
         const EkfNoise& noise)
    : model_(model), noise_(noise) {
  if (model_ == MotionModel::ConstantVelocity) {
    x_ = Eigen::VectorXd::Zero(4);
    x_.head<2>() = pos;
    P_ = Eigen::MatrixXd::Zero(4, 4);
    P_.topLeftCorner<2, 2>() = pos_cov;
    P_(2, 2) = P_(3, 3) = noise_.init_vel_std * noise_.init_vel_std;
  } else {
    x_ = Eigen::VectorXd::Zero(5);
    x_.head<2>() = pos;
    P_ = Eigen::MatrixXd::Zero(5, 5);
    P_.topLeftCorner<2, 2>() = pos_cov;
    P_(2, 2) = noise_.init_vel_std * noise_.init_vel_std;
    P_(3, 3) = M_PI * M_PI;  // heading unknown at birth
    P_(4, 4) = noise_.init_yaw_rate_std * noise_.init_yaw_rate_std;
  }
}

Eigen::VectorXd Ekf::transition(MotionModel model, const Eigen::VectorXd& x, double dt) {
  Eigen::VectorXd y = x;
  if (model == MotionModel::ConstantVelocity) {
    y(0) += x(2) * dt;
    y(1) += x(3) * dt;
    return y;
  }
  const double v = x(2), yaw = x(3), w = x(4);
  if (std::abs(w) > kYawRateEps) {
    y(0) += v / w * (std::sin(yaw + w * dt) - std::sin(yaw));
    y(1) += v / w * (-std::cos(yaw + w * dt) + std::cos(yaw));
  } else {
    // Second-order expansion in w keeps the map smooth (and its Jacobian exact) near w = 0.
    y(0) += v * std::cos(yaw) * dt - 0.5 * v * std::sin(yaw) * w * dt * dt;
    y(1) += v * std::sin(yaw) * dt + 0.5 * v * std::cos(yaw) * w * dt * dt;
  }
  y(3) = wrap_angle(yaw + w * dt);
  return y;
}

Eigen::MatrixXd Ekf::transition_jacobian(MotionModel model, const Eigen::VectorXd& x, double dt) {
  if (model == MotionModel::ConstantVelocity) {
    Eigen::MatrixXd F = Eigen::MatrixXd::Identity(4, 4);
    F(0, 2) = dt;
    F(1, 3) = dt;
    return F;
  }
  const double v = x(2), yaw = x(3), w = x(4);
  Eigen::MatrixXd F = Eigen::MatrixXd::Identity(5, 5);
  if (std::abs(w) > kYawRateEps) {
    const double s0 = std::sin(yaw), c0 = std::cos(yaw);
    const double s1 = std::sin(yaw + w * dt), c1 = std::cos(yaw + w * dt);
    F(0, 2) = (s1 - s0) / w;
    F(0, 3) = v / w * (c1 - c0);
    F(0, 4) = v * dt * c1 / w - v / (w * w) * (s1 - s0);
    F(1, 2) = (-c1 + c0) / w;
    F(1, 3) = v / w * (s1 - s0);
    F(1, 4) = v * dt * s1 / w - v / (w * w) * (-c1 + c0);
  } else {
    // Jacobian of the second-order expansion used in transition().
    const double s0 = std::sin(yaw), c0 = std::cos(yaw), dt2 = dt * dt;
    F(0, 2) = c0 * dt - 0.5 * s0 * w * dt2;
    F(0, 3) = -v * s0 * dt - 0.5 * v * c0 * w * dt2;
    F(0, 4) = -0.5 * v * s0 * dt2;
    F(1, 2) = s0 * dt + 0.5 * c0 * w * dt2;
    F(1, 3) = v * c0 * dt - 0.5 * v * s0 * w * dt2;
    F(1, 4) = 0.5 * v * c0 * dt2;
  }
  F(3, 4) = dt;
  return F;
}

Eigen::MatrixXd Ekf::process_noise(double dt) const {
  const double qa = noise_.accel_std * noise_.accel_std;
  if (model_ == MotionModel::ConstantVelocity) {
    // Discrete white-noise acceleration model, independent in x and y.
    const double dt2 = dt * dt, dt3 = dt2 * dt, dt4 = dt3 * dt;
    Eigen::MatrixXd Q = Eigen::MatrixXd::Zero(4, 4);
    Q(0, 0) = Q(1, 1) = dt4 / 4.0 * qa;
    Q(0, 2) = Q(2, 0) = Q(1, 3) = Q(3, 1) = dt3 / 2.0 * qa;
    Q(2, 2) = Q(3, 3) = dt2 * qa;
    return Q;
  }
  const double qw = noise_.yaw_accel_std * noise_.yaw_accel_std;
  const double yaw = x_(3);
  Eigen::MatrixXd G = Eigen::MatrixXd::Zero(5, 2);
  G(0, 0) = 0.5 * dt * dt * std::cos(yaw);
  G(1, 0) = 0.5 * dt * dt * std::sin(yaw);
  G(2, 0) = dt;
  G(3, 1) = 0.5 * dt * dt;
  G(4, 1) = dt;
  Eigen::Matrix2d Qn = Eigen::Matrix2d::Zero();
  Qn(0, 0) = qa;
  Qn(1, 1) = qw;
  Eigen::MatrixXd Q = G * Qn * G.transpose();
  Q(0, 0) += noise_.ctrv_pos_std * noise_.ctrv_pos_std * dt;
  Q(1, 1) += noise_.ctrv_pos_std * noise_.ctrv_pos_std * dt;
  return Q;
}

void Ekf::predict(double dt) {
  const Eigen::MatrixXd F = transition_jacobian(model_, x_, dt);
  const Eigen::MatrixXd Q = process_noise(dt);
  x_ = transition(model_, x_, dt);
  P_ = F * P_ * F.transpose() + Q;
  P_ = 0.5 * (P_ + P_.transpose());
}

void Ekf::set_speed_heading(double speed, double yaw, double speed_var, double yaw_var) {
  if (model_ != MotionModel::CTRV) return;
  x_(2) = speed;
  x_(3) = wrap_angle(yaw);
  for (int i = 0; i < 5; ++i) {
    if (i == 2 || i == 3) continue;
    P_(2, i) = P_(i, 2) = 0.0;
    P_(3, i) = P_(i, 3) = 0.0;
  }
  P_(2, 3) = P_(3, 2) = 0.0;
  P_(2, 2) = speed_var;
  P_(3, 3) = yaw_var;
}

Eigen::Vector2d Ekf::innovation(const Eigen::Vector2d& z) const { return z - x_.head<2>(); }

Eigen::Matrix2d Ekf::innovation_cov(const Eigen::Matrix2d& R) const {
  return P_.topLeftCorner<2, 2>() + R;
}

double Ekf::mahalanobis2(const Eigen::Vector2d& z, const Eigen::Matrix2d& R) const {
  const Eigen::Vector2d y = innovation(z);
  return y.dot(innovation_cov(R).ldlt().solve(y));
}

void Ekf::update(const Eigen::Vector2d& z, const Eigen::Matrix2d& R) {
  const Eigen::MatrixXd H = observation_matrix(model_);
  const Eigen::Vector2d y = innovation(z);
  const Eigen::Matrix2d S = innovation_cov(R);
  const Eigen::MatrixXd K = P_ * H.transpose() * S.inverse();
  x_ += K * y;
  if (model_ == MotionModel::CTRV) x_(3) = wrap_angle(x_(3));
  // Joseph form keeps P symmetric positive semi-definite.
  const int n = static_cast<int>(x_.size());
  const Eigen::MatrixXd I_KH = Eigen::MatrixXd::Identity(n, n) - K * H;
  P_ = I_KH * P_ * I_KH.transpose() + K * R * K.transpose();
}

Eigen::Vector2d Ekf::velocity() const {
  if (model_ == MotionModel::ConstantVelocity) return x_.segment<2>(2);
  return Eigen::Vector2d(x_(2) * std::cos(x_(3)), x_(2) * std::sin(x_(3)));
}

}  // namespace rt3d
