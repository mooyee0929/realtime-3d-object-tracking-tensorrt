// Synthetic driving scenes with exact ground truth, for testing lifting + tracking without
// KITTI. A moving ego camera (KITTI intrinsics) observes cars and pedestrians that follow
// piecewise constant-turn-rate motion. Each frame yields 2-D boxes from projecting the 3-D
// boxes, with pixel noise, random misses, occlusion by nearer objects and false positives.
#pragma once

#include <Eigen/Dense>
#include <cstdint>
#include <optional>
#include <vector>

#include "rt3d/lifting.hpp"
#include "rt3d/metrics.hpp"
#include "rt3d/tracker.hpp"

namespace rt3d {

enum SimClass { kCar = 0, kPedestrian = 1 };

struct SimConfig {
  int frames = 200;
  double dt = 0.1;  // KITTI runs at 10 Hz
  int n_cars = 12;
  int n_pedestrians = 6;
  double pixel_std = 2.0;        // noise on every box edge [px]
  double p_miss = 0.1;           // independent detector misses
  double fp_rate = 0.5;          // false positives per frame (Poisson mean)
  double occlusion_threshold = 0.5;  // fraction of a box hidden by nearer boxes -> missed
  double gt_min_visibility = 0.25;   // objects less visible than this are not ground truth
  double ego_speed = 10.0;       // [m/s]
  double ego_yaw_rate_amp = 0.15;  // [rad/s], sinusoidal steering
  double ego_yaw_period = 8.0;   // [s]
  double max_range = 60.0;       // [m], GT and detections beyond are ignored
  // True camera pitch minus the pitch the lifting assumes (vehicle pitch from braking, load,
  // road slope) [rad]. The simulator renders with the true pitch.
  double camera_pitch_error = 0.0;
  uint64_t seed = 0;
  PinholeCamera camera{};
};

struct SimBox {
  double x1, y1, x2, y2;
  int cls;
  int gt_id;  // -1 for false positives
};

struct SimFrame {
  Pose2 world_from_ego;
  std::vector<IdPoint> gt_world;  // objects in the field of view and range (centres)
  std::vector<int> gt_cls;
  std::vector<SimBox> boxes;      // what the 2-D detector reports
};

std::vector<SimFrame> simulate_sequence(const SimConfig& cfg);

enum class LiftMethod { GroundPlane, HeightPrior, Fused };

struct LiftParams {
  LiftMethod method = LiftMethod::GroundPlane;
  double center_offset_car = 1.5;  // [m] near face -> centre, pushed along the viewing ray
  double center_offset_ped = 0.3;
  double height_car = 1.5, height_car_std = 0.08;  // class height priors [m]
  double height_ped = 1.72, height_ped_std = 0.08;
};

// Lifts one box with the configured method; nullopt if it cannot be lifted.
std::optional<LiftedPoint> lift_detection(const PinholeCamera& cam, const SimBox& b,
                                          double pixel_std, const LiftParams& lp,
                                          double max_range);

struct RangeBucketError {
  double lo, hi;
  int n = 0;
  double mean_abs = 0.0;  // mean Euclidean error [m]
};

struct SimEvalResult {
  MotSummary mot;
  std::vector<RangeBucketError> detection_error;  // lifted detections vs their own GT object
  std::vector<RangeBucketError> track_error;      // CLEAR-matched tracks vs GT
  double mean_step_us = 0.0;                      // tracker step wall time
};

// Lifts the simulated boxes, runs the tracker over the sequence and scores it.
SimEvalResult evaluate_tracking(const std::vector<SimFrame>& frames, const SimConfig& cfg,
                                const TrackerParams& tp, const LiftParams& lp,
                                double match_threshold = 2.0);

}  // namespace rt3d
