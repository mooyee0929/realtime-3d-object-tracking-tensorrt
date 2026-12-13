// Extended Kalman filters for 2-D (bird's-eye-view) object motion.
//
// Two motion models share one interface:
//   * ConstantVelocity (CV): state [px, py, vx, vy], linear, so the EKF is a plain KF.
//   * CTRV (constant turn rate and velocity): state [px, py, v, yaw, yaw_rate], nonlinear.
// Both observe position only: z = [px, py].
#pragma once

#include <Eigen/Dense>

namespace rt3d {

enum class MotionModel { ConstantVelocity, CTRV };

struct EkfNoise {
  double accel_std = 2.0;      // longitudinal acceleration noise [m/s^2]
  double yaw_accel_std = 0.5;  // yaw acceleration noise [rad/s^2] (CTRV only)
  double init_vel_std = 10.0;  // prior std of the unknown initial speed [m/s]
  double init_yaw_rate_std = 1.0;  // prior std of the initial yaw rate [rad/s] (CTRV)
  // CTRV only: isotropic position random walk [m/sqrt(s)]. The CTRV noise model has no lateral
  // component, so without it the filter is over-confident across the heading direction.
  double ctrv_pos_std = 1.0;
};

class Ekf {
 public:
  Ekf(MotionModel model, const Eigen::Vector2d& pos, const Eigen::Matrix2d& pos_cov,
      const EkfNoise& noise = {});

  void predict(double dt);
  // CTRV only: overwrite speed and heading (e.g. from the first two detections of a track,
  // since heading is unobservable from a single position) and reset their covariance.
  void set_speed_heading(double speed, double yaw, double speed_var, double yaw_var);
  // Standard EKF update with a position measurement.
  void update(const Eigen::Vector2d& z, const Eigen::Matrix2d& R);

  // Innovation and its covariance for a candidate measurement (no state change).
  Eigen::Vector2d innovation(const Eigen::Vector2d& z) const;
  Eigen::Matrix2d innovation_cov(const Eigen::Matrix2d& R) const;
  // Squared Mahalanobis distance of z under the predicted measurement distribution.
  double mahalanobis2(const Eigen::Vector2d& z, const Eigen::Matrix2d& R) const;

  Eigen::Vector2d position() const { return x_.head<2>(); }
  Eigen::Vector2d velocity() const;
  Eigen::Matrix2d position_cov() const { return P_.topLeftCorner<2, 2>(); }
  const Eigen::VectorXd& state() const { return x_; }
  const Eigen::MatrixXd& covariance() const { return P_; }
  MotionModel model() const { return model_; }

  // Process model and its Jacobian, exposed for testing.
  static Eigen::VectorXd transition(MotionModel model, const Eigen::VectorXd& x, double dt);
  static Eigen::MatrixXd transition_jacobian(MotionModel model, const Eigen::VectorXd& x,
                                             double dt);
  Eigen::MatrixXd process_noise(double dt) const;

 private:
  MotionModel model_;
  EkfNoise noise_;
  Eigen::VectorXd x_;
  Eigen::MatrixXd P_;
};

double wrap_angle(double a);

}  // namespace rt3d
