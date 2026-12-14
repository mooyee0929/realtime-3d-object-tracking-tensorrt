#include "rt3d/tracker.hpp"

#include <algorithm>
#include <cmath>

#include "rt3d/hungarian.hpp"

namespace rt3d {

Eigen::Matrix2d Pose2::R() const {
  const double c = std::cos(yaw), s = std::sin(yaw);
  Eigen::Matrix2d r;
  r << c, -s, s, c;
  return r;
}

double box_iou(const Eigen::Vector4d& a, const Eigen::Vector4d& b) {
  const double iw = std::min(a[2], b[2]) - std::max(a[0], b[0]);
  const double ih = std::min(a[3], b[3]) - std::max(a[1], b[1]);
  if (iw <= 0 || ih <= 0) return 0.0;
  const double inter = iw * ih;
  const double ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
  return ua > 0 ? inter / ua : 0.0;
}

TrackState MultiObjectTracker::to_state(const Track& t) const {
  return TrackState{t.id,   t.cls,    t.ekf.position(), t.ekf.velocity(), t.ekf.position_cov(),
                    t.hits, t.misses, t.confirmed,      t.updated,        t.det_index};
}

std::vector<TrackState> MultiObjectTracker::tracks() const {
  std::vector<TrackState> out;
  out.reserve(tracks_.size());
  for (const auto& t : tracks_) out.push_back(to_state(t));
  return out;
}

std::vector<TrackState> MultiObjectTracker::step(const std::vector<Detection>& dets, double dt,
                                                 const Pose2& world_from_ego) {
  const Pose2 pose = params_.ego_compensation ? world_from_ego : Pose2{};
  const Eigen::Matrix2d Rw = pose.R();

  // Detections in the world frame.
  std::vector<Eigen::Vector2d> z(dets.size());
  std::vector<Eigen::Matrix2d> Rz(dets.size());
  for (size_t j = 0; j < dets.size(); ++j) {
    z[j] = pose.apply(dets[j].pos);
    Rz[j] = Rw * dets[j].cov * Rw.transpose() +
            params_.min_extra_cov * Eigen::Matrix2d::Identity();
  }

  for (auto& t : tracks_) {
    t.ekf.predict(dt);
    t.updated = false;
    t.det_index = -1;
  }

  // Cost matrix: squared Mahalanobis (or Euclidean) distance, forbidden outside the gate or
  // across classes; optionally plus an image-box IoU term. Two stages (ByteTrack): high-score
  // detections against all tracks, then low-score detections against the confirmed tracks left.
  constexpr double kForbidden = 1e9;
  auto pair_cost = [&](size_t i, size_t j) -> double {
    if (tracks_[i].cls != dets[j].cls) return kForbidden;
    double c;
    if (params_.mahalanobis_gating) {
      c = tracks_[i].ekf.mahalanobis2(z[j], Rz[j]);
      if (c > params_.gate_chi2) return kForbidden;
    } else {
      const double d = (tracks_[i].ekf.position() - z[j]).norm();
      if (d > params_.euclidean_gate) return kForbidden;
      c = d * d;
    }
    if (params_.iou_weight > 0 || params_.iou_gate > 0) {
      const double iou = box_iou(tracks_[i].box, dets[j].box);
      if (params_.iou_gate > 0 && iou < params_.iou_gate) return kForbidden;
      c += params_.iou_weight * (1.0 - iou);
    }
    return c;
  };
  std::vector<int> assign(tracks_.size(), -1);
  auto associate = [&](const std::vector<size_t>& ti, const std::vector<size_t>& dj) {
    if (ti.empty() || dj.empty()) return;
    Eigen::MatrixXd cost(ti.size(), dj.size());
    for (size_t a = 0; a < ti.size(); ++a)
      for (size_t b = 0; b < dj.size(); ++b) cost(a, b) = pair_cost(ti[a], dj[b]);
    const std::vector<int> r = solve_assignment(cost, kForbidden);
    for (size_t a = 0; a < ti.size(); ++a)
      if (r[a] >= 0) assign[ti[a]] = static_cast<int>(dj[r[a]]);
  };
  std::vector<size_t> all_tracks(tracks_.size()), high, low;
  for (size_t i = 0; i < tracks_.size(); ++i) all_tracks[i] = i;
  for (size_t j = 0; j < dets.size(); ++j) (dets[j].low ? low : high).push_back(j);
  associate(all_tracks, high);
  std::vector<size_t> left;
  for (size_t i = 0; i < tracks_.size(); ++i)
    if (assign[i] < 0 && tracks_[i].confirmed) left.push_back(i);
  associate(left, low);

  std::vector<char> det_used(dets.size(), 0);
  for (size_t i = 0; i < tracks_.size(); ++i) {
    Track& t = tracks_[i];
    const int j = assign[i];
    if (j < 0) {
      ++t.misses;
      continue;
    }
    det_used[j] = 1;
    if (t.ekf.model() == MotionModel::CTRV && !t.motion_initialized) {
      // Heading is unobservable from one point: take it from the first displacement.
      const Eigen::Vector2d d = z[j] - t.first_pos;
      const double elapsed = std::max(dt * t.hits, 1e-3);
      const double speed = d.norm() / elapsed;
      const double var = (Rz[j].trace() + t.ekf.position_cov().trace()) / (elapsed * elapsed);
      // Heading variance from the displacement noise: var(yaw) ~ var(d) / |d|^2.
      const double yaw_var = std::min(M_PI * M_PI, var / std::max(speed * speed, 1e-2));
      t.ekf.set_speed_heading(speed, std::atan2(d.y(), d.x()), var + 1.0, yaw_var);
      t.motion_initialized = true;
    }
    t.ekf.update(z[j], Rz[j]);
    t.updated = true;
    t.det_index = j;
    t.box = dets[j].box;
    ++t.hits;
    t.misses = 0;
    if (t.hits >= params_.min_hits) t.confirmed = true;
  }

  // Deletion: tentative tracks die on their first miss, confirmed ones after max_misses.
  std::vector<Track> alive;
  alive.reserve(tracks_.size() + dets.size());
  for (auto& t : tracks_) {
    const bool dead = t.confirmed ? t.misses > params_.max_misses : t.misses > 0;
    if (!dead) alive.push_back(std::move(t));
  }
  tracks_ = std::move(alive);

  // Birth: every unmatched detection starts a tentative track.
  for (size_t j = 0; j < dets.size(); ++j) {
    if (det_used[j] || dets[j].low) continue;
    Track t{next_id_++, dets[j].cls, Ekf(params_.model, z[j], Rz[j], params_.noise), 1, 0,
            false, false, z[j], false, static_cast<int>(j), dets[j].box};
    t.first_pos = z[j];
    t.updated = true;
    t.confirmed = params_.min_hits <= 1;
    tracks_.push_back(std::move(t));
  }

  std::vector<TrackState> out;
  for (const auto& t : tracks_)
    if (t.confirmed && (t.updated || t.misses <= params_.output_coasting))
      out.push_back(to_state(t));
  return out;
}

}  // namespace rt3d
