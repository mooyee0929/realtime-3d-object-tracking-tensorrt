// Monocular 3-D lifting with a flat-ground assumption.
//
// Frames:
//   camera: x right, y down, z forward (OpenCV convention).
//   level : camera frame with the pitch removed (y points straight down to the ground).
//   ego   : x forward, y left, origin on the ground below the camera (BEV frame).
#pragma once

#include <Eigen/Dense>
#include <optional>

namespace rt3d {

struct PinholeCamera {
  double fx = 721.5377, fy = 721.5377, cx = 609.5593, cy = 172.854;  // KITTI 0000 P2
  int width = 1242, height = 375;
  double height_above_ground = 1.65;  // [m], KITTI camera height
  double pitch = 0.0;                 // [rad], positive = camera tilted down

  // Rotation taking camera-frame directions to the level frame.
  Eigen::Matrix3d level_from_camera() const;
  // Projects a camera-frame point to pixels; nullopt if behind the camera.
  std::optional<Eigen::Vector2d> project(const Eigen::Vector3d& p_cam) const;
};

// Ego-frame ground point (x forward, y left) -> camera-frame 3-D point.
Eigen::Vector3d ground_to_camera(const PinholeCamera& cam, const Eigen::Vector2d& ground_ego);
// Camera-frame point -> ego frame (x forward, y left, z up), origin on the ground.
Eigen::Vector3d camera_to_ego(const PinholeCamera& cam, const Eigen::Vector3d& p_cam);

struct LiftedPoint {
  Eigen::Vector2d ground;  // ego frame [m]
  Eigen::Matrix2d cov;     // propagated from pixel noise [m^2]
};

// Intersects the viewing ray through pixel (u, v) with the ground plane. Returns nullopt when
// the ray does not hit the ground in front of the camera (at or above the horizon) or the hit
// is farther than max_range. The covariance is J diag(su^2, sv^2) J^T with J the Jacobian of
// the pixel -> ground map (central differences).
std::optional<LiftedPoint> lift_ground_pixel(const PinholeCamera& cam, const Eigen::Vector2d& uv,
                                             double pixel_std_u, double pixel_std_v,
                                             double max_range = 80.0);

// Lifts a 2-D box: the bottom-center pixel lies on the ground at the box's near face, so the
// result is pushed back along the viewing ray by `center_offset` metres to approximate the
// object's centre.
std::optional<LiftedPoint> lift_box(const PinholeCamera& cam, double x1, double y1, double x2,
                                    double y2, double pixel_std, double center_offset,
                                    double max_range = 80.0);

// Lifts a 2-D box with a class height prior instead of the ground plane: depth along the
// optical axis Z = fy * H / (box height in px), placed on the ray through the box centre and
// projected to the ground. Independent of camera height and pitch errors, but sensitive to the
// object's true height (std `height_std`) and to box-height noise. Covariance by central
// differences over (u, v_top, v_bottom, H).
std::optional<LiftedPoint> lift_box_height_prior(const PinholeCamera& cam, double x1, double y1,
                                                 double x2, double y2, double object_height,
                                                 double height_std, double pixel_std,
                                                 double center_offset, double max_range = 80.0);

// Information-weighted combination of two estimates (treated as independent).
LiftedPoint fuse(const LiftedPoint& a, const LiftedPoint& b);

enum class LiftMethod { GroundPlane, HeightPrior, Fused };

// Per-class lifting configuration. Classes: 0 car, 1 pedestrian, 2 cyclist.
struct LiftParams {
  LiftMethod method = LiftMethod::GroundPlane;
  double center_offset_car = 1.5;  // [m] near face -> centre, pushed along the viewing ray
  double center_offset_ped = 0.3;  // also used for cyclists
  double height_car = 1.5, height_car_std = 0.08;  // class height priors [m]
  double height_ped = 1.72, height_ped_std = 0.08;
};

// Lifts a 2-D box of tracker class `cls` with the configured method.
std::optional<LiftedPoint> lift_box_with(const PinholeCamera& cam, double x1, double y1, double x2,
                                         double y2, int cls, double pixel_std,
                                         const LiftParams& lp, double max_range = 80.0);

}  // namespace rt3d
