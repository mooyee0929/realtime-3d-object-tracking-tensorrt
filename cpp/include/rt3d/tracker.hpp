// Multi-object tracker in the world BEV frame: EKF per track, Mahalanobis gating, Hungarian
// association, tentative -> confirmed -> deleted life cycle, ego-motion compensation.
#pragma once

#include <Eigen/Dense>
#include <vector>

#include "rt3d/ekf.hpp"

namespace rt3d {

// Planar rigid transform: world_from_ego.
struct Pose2 {
  double x = 0, y = 0, yaw = 0;
  Eigen::Matrix2d R() const;
  Eigen::Vector2d t() const { return {x, y}; }
  Eigen::Vector2d apply(const Eigen::Vector2d& p) const { return R() * p + t(); }
  Eigen::Vector2d apply_inverse(const Eigen::Vector2d& p) const {
    return R().transpose() * (p - t());
  }
};

// One detection lifted to the ego BEV frame.
struct Detection {
  Eigen::Vector2d pos;  // ego frame [m]
  Eigen::Matrix2d cov;  // ego frame [m^2]
  int cls = 0;
  float score = 1.0f;
  // Image box (x1, y1, x2, y2) [px]; used only when TrackerParams::iou_weight > 0.
  Eigen::Vector4d box = Eigen::Vector4d::Zero();
  // Low-confidence detection (ByteTrack-style second stage): may update a confirmed track that
  // found no high-confidence match, never starts a track.
  bool low = false;
};

// Intersection over union of two (x1, y1, x2, y2) boxes.
double box_iou(const Eigen::Vector4d& a, const Eigen::Vector4d& b);

struct TrackerParams {
  MotionModel model = MotionModel::ConstantVelocity;
  EkfNoise noise{};
  bool mahalanobis_gating = true;
  double gate_chi2 = 9.21;            // chi-square 99% quantile, 2 dof
  double euclidean_gate = 3.0;        // [m], used when mahalanobis_gating == false
  bool ego_compensation = true;       // false: treat the ego frame as the world frame
  int min_hits = 2;                   // hits before a track is confirmed
  int max_misses = 3;                 // consecutive misses before deletion
  double min_extra_cov = 0.05;        // [m^2] added to R for unmodelled lifting error
  int output_coasting = 1;            // also report confirmed tracks missed for <= N frames
  // Association cost = Mahalanobis^2 + iou_weight * (1 - IoU(track's last image box, detection
  // box)); 0 = BEV distance only. Pairs below iou_gate are forbidden (0 = no IoU gate).
  double iou_weight = 0.0;
  double iou_gate = 0.0;
};

struct TrackState {
  int id;
  int cls;
  Eigen::Vector2d pos;  // world frame
  Eigen::Vector2d vel;  // world frame
  Eigen::Matrix2d pos_cov;
  int hits;
  int misses;
  bool confirmed;
  bool updated;  // matched to a detection this frame
  int det_index;  // index of that detection in step()'s input, -1 when coasting
};

class MultiObjectTracker {
 public:
  explicit MultiObjectTracker(const TrackerParams& params) : params_(params) {}

  // Runs one predict-associate-update cycle. `world_from_ego` is the ego pose at this frame
  // (e.g. from odometry / KITTI oxts). Returns the confirmed tracks updated in this frame
  // (plus coasting ones, see TrackerParams::output_coasting).
  std::vector<TrackState> step(const std::vector<Detection>& detections, double dt,
                               const Pose2& world_from_ego);

  // All live tracks, including tentative and coasting ones.
  std::vector<TrackState> tracks() const;
  const TrackerParams& params() const { return params_; }

 private:
  struct Track {
    int id;
    int cls;
    Ekf ekf;
    int hits = 1;
    int misses = 0;
    bool confirmed = false;
    bool updated = false;
    Eigen::Vector2d first_pos;
    bool motion_initialized = false;
    int det_index = -1;
    Eigen::Vector4d box = Eigen::Vector4d::Zero();
  };
  TrackState to_state(const Track& t) const;

  TrackerParams params_;
  std::vector<Track> tracks_;
  int next_id_ = 0;
};

}  // namespace rt3d
