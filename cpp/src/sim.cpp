#include "rt3d/sim.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <optional>
#include <random>

namespace rt3d {

namespace {

struct Obj {
  int id, cls;
  double x, y, yaw, speed, yaw_rate;
  double length, width, height;
  double next_turn_change;  // simulation time of the next yaw-rate change
};

struct Projected {
  int idx;
  double depth;
  double x1, y1, x2, y2;
};

class Sim {
 public:
  explicit Sim(const SimConfig& c) : cfg_(c), rng_(c.seed) {}

  std::vector<SimFrame> run() {
    for (int i = 0; i < cfg_.n_cars; ++i) objs_.push_back(spawn(kCar, true));
    for (int i = 0; i < cfg_.n_pedestrians; ++i) objs_.push_back(spawn(kPedestrian, true));
    std::vector<SimFrame> frames;
    frames.reserve(cfg_.frames);
    for (int f = 0; f < cfg_.frames; ++f) {
      if (f > 0) advance();
      frames.push_back(observe());
    }
    return frames;
  }

 private:
  double uni(double a, double b) { return std::uniform_real_distribution<double>(a, b)(rng_); }
  double gauss(double s) { return std::normal_distribution<double>(0.0, s)(rng_); }
  bool bern(double p) { return std::bernoulli_distribution(p)(rng_); }

  Obj spawn(int cls, bool initial) {
    Obj o{};
    o.id = next_id_++;
    o.cls = cls;
    // Place relative to the ego, ahead (anywhere in range at start, far ahead on respawn).
    const double fwd = initial ? uni(5.0, cfg_.max_range) : uni(0.6, 1.0) * cfg_.max_range;
    const double lat = cls == kCar ? uni(-12.0, 12.0) : uni(-15.0, 15.0);
    const Eigen::Vector2d w = ego_.apply(Eigen::Vector2d(fwd, lat));
    o.x = w.x();
    o.y = w.y();
    if (cls == kCar) {
      const bool oncoming = bern(0.4);
      o.yaw = ego_.yaw + (oncoming ? M_PI : 0.0) + gauss(0.1);
      o.speed = bern(0.2) ? 0.0 : uni(3.0, 14.0);  // some parked cars
      o.length = uni(3.5, 4.8);
      o.width = uni(1.6, 1.9);
      o.height = uni(1.4, 1.6);
    } else {
      o.yaw = uni(-M_PI, M_PI);
      o.speed = bern(0.3) ? 0.0 : uni(0.5, 1.8);
      o.length = 0.5;
      o.width = 0.6;
      o.height = uni(1.6, 1.85);
    }
    o.yaw_rate = 0.0;
    o.next_turn_change = t_ + uni(1.0, 4.0);
    return o;
  }

  void advance() {
    const double dt = cfg_.dt;
    t_ += dt;
    // Ego: constant speed, sinusoidal yaw rate.
    const double w = cfg_.ego_yaw_rate_amp * std::sin(2 * M_PI * t_ / cfg_.ego_yaw_period);
    ego_.x += cfg_.ego_speed * std::cos(ego_.yaw) * dt;
    ego_.y += cfg_.ego_speed * std::sin(ego_.yaw) * dt;
    ego_.yaw += w * dt;
    for (auto& o : objs_) {
      if (t_ >= o.next_turn_change) {
        const double max_w = o.cls == kCar ? 0.3 : 0.8;
        o.yaw_rate = bern(0.6) ? 0.0 : uni(-max_w, max_w);
        o.next_turn_change = t_ + uni(1.0, 4.0);
      }
      o.x += o.speed * std::cos(o.yaw) * dt;
      o.y += o.speed * std::sin(o.yaw) * dt;
      o.yaw += o.yaw_rate * dt;
      const Eigen::Vector2d rel = ego_.apply_inverse(Eigen::Vector2d(o.x, o.y));
      if (rel.x() < -15.0 || rel.norm() > cfg_.max_range + 30.0 || std::abs(rel.y()) > 40.0)
        o = spawn(o.cls, false);  // left the area: new object, new id
    }
  }

  std::optional<Projected> project_box(const Obj& o, int idx) const {
    PinholeCamera cam = cfg_.camera;
    cam.pitch += cfg_.camera_pitch_error;
    const double c = std::cos(o.yaw), s = std::sin(o.yaw);
    double x1 = 1e18, y1 = 1e18, x2 = -1e18, y2 = -1e18;
    for (int k = 0; k < 8; ++k) {
      const double dl = ((k & 1) ? 0.5 : -0.5) * o.length;
      const double dw = ((k & 2) ? 0.5 : -0.5) * o.width;
      const double z = (k & 4) ? o.height : 0.0;
      const Eigen::Vector2d wpt(o.x + c * dl - s * dw, o.y + s * dl + c * dw);
      const Eigen::Vector2d e = ego_.apply_inverse(wpt);
      // ego (x fwd, y left, z up) -> level -> camera
      const Eigen::Vector3d p_level(-e.y(), cam.height_above_ground - z, e.x());
      const Eigen::Vector3d p_cam = cam.level_from_camera().transpose() * p_level;
      if (p_cam.z() < 0.5) return std::nullopt;
      const auto uv = cam.project(p_cam);
      x1 = std::min(x1, uv->x());
      y1 = std::min(y1, uv->y());
      x2 = std::max(x2, uv->x());
      y2 = std::max(y2, uv->y());
    }
    // Clip to the image; require the box centre to be inside.
    const double cxp = 0.5 * (x1 + x2);
    if (cxp < 0 || cxp >= cam.width || y2 < 0 || y1 >= cam.height) return std::nullopt;
    x1 = std::max(0.0, x1);
    y1 = std::max(0.0, y1);
    x2 = std::min<double>(cam.width - 1, x2);
    y2 = std::min<double>(cam.height - 1, y2);
    if (x2 - x1 < 2 || y2 - y1 < 2) return std::nullopt;
    const Eigen::Vector2d e = ego_.apply_inverse(Eigen::Vector2d(o.x, o.y));
    return Projected{idx, e.norm(), x1, y1, x2, y2};
  }

  SimFrame observe() {
    SimFrame fr;
    fr.world_from_ego = ego_;
    std::vector<Projected> vis;
    for (size_t i = 0; i < objs_.size(); ++i) {
      const auto p = project_box(objs_[i], static_cast<int>(i));
      if (!p || p->depth > cfg_.max_range) continue;
      vis.push_back(*p);
    }
    std::sort(vis.begin(), vis.end(),
              [](const Projected& a, const Projected& b) { return a.depth < b.depth; });
    for (size_t a = 0; a < vis.size(); ++a) {
      const Projected& p = vis[a];
      // Occlusion: fraction of a 12x12 sample grid covered by any nearer box.
      int covered = 0;
      constexpr int kGrid = 12;
      for (int gy = 0; gy < kGrid; ++gy)
        for (int gx = 0; gx < kGrid; ++gx) {
          const double u = p.x1 + (gx + 0.5) / kGrid * (p.x2 - p.x1);
          const double v = p.y1 + (gy + 0.5) / kGrid * (p.y2 - p.y1);
          for (size_t b = 0; b < a; ++b)
            if (u >= vis[b].x1 && u <= vis[b].x2 && v >= vis[b].y1 && v <= vis[b].y2) {
              ++covered;
              break;
            }
        }
      const double occluded = static_cast<double>(covered) / (kGrid * kGrid);
      const Obj& o = objs_[p.idx];
      // Ground truth keeps partially occluded objects (the tracker must coast through them)
      // but not ones that are almost entirely hidden.
      if (1.0 - occluded >= cfg_.gt_min_visibility) {
        fr.gt_world.push_back({o.id, {o.x, o.y}});
        fr.gt_cls.push_back(o.cls);
      }
      if (occluded > cfg_.occlusion_threshold) continue;
      if (bern(cfg_.p_miss)) continue;
      fr.boxes.push_back({p.x1 + gauss(cfg_.pixel_std), p.y1 + gauss(cfg_.pixel_std),
                          p.x2 + gauss(cfg_.pixel_std), p.y2 + gauss(cfg_.pixel_std), o.cls,
                          o.id});
    }
    // False positives: object-sized boxes at random ground points in view.
    const int n_fp = std::poisson_distribution<int>(cfg_.fp_rate)(rng_);
    for (int k = 0; k < n_fp; ++k) {
      Obj ghost{};
      ghost.cls = bern(0.7) ? kCar : kPedestrian;
      const Eigen::Vector2d w = ego_.apply(Eigen::Vector2d(uni(5.0, 50.0), uni(-10.0, 10.0)));
      ghost.x = w.x();
      ghost.y = w.y();
      ghost.yaw = uni(-M_PI, M_PI);
      ghost.length = ghost.cls == kCar ? 4.0 : 0.5;
      ghost.width = ghost.cls == kCar ? 1.7 : 0.6;
      ghost.height = ghost.cls == kCar ? 1.5 : 1.7;
      const auto p = project_box(ghost, -1);
      if (!p) continue;
      fr.boxes.push_back({p->x1, p->y1, p->x2, p->y2, ghost.cls, -1});
    }
    return fr;
  }

  SimConfig cfg_;
  std::mt19937_64 rng_;
  std::vector<Obj> objs_;
  Pose2 ego_{};
  double t_ = 0.0;
  int next_id_ = 0;
};

}  // namespace

std::vector<SimFrame> simulate_sequence(const SimConfig& cfg) { return Sim(cfg).run(); }

namespace {
std::vector<RangeBucketError> make_buckets() {
  return {{0, 20}, {20, 40}, {40, 60}};
}
void add_error(std::vector<RangeBucketError>& b, double range, double err) {
  for (auto& x : b)
    if (range >= x.lo && range < x.hi) {
      x.mean_abs += err;
      ++x.n;
    }
}
void finish(std::vector<RangeBucketError>& b) {
  for (auto& x : b)
    if (x.n > 0) x.mean_abs /= x.n;
}
}  // namespace

std::optional<LiftedPoint> lift_detection(const PinholeCamera& cam, const SimBox& b,
                                          double pixel_std, const LiftParams& lp,
                                          double max_range) {
  const bool car = b.cls == kCar;
  const double off = car ? lp.center_offset_car : lp.center_offset_ped;
  const double H = car ? lp.height_car : lp.height_ped;
  const double Hs = car ? lp.height_car_std : lp.height_ped_std;
  const double px = std::max(pixel_std, 0.5);  // never claim a perfect box
  auto ground = [&] { return lift_box(cam, b.x1, b.y1, b.x2, b.y2, px, off, max_range); };
  auto height = [&] {
    return lift_box_height_prior(cam, b.x1, b.y1, b.x2, b.y2, H, Hs, px, off, max_range);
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

SimEvalResult evaluate_tracking(const std::vector<SimFrame>& frames, const SimConfig& cfg,
                                const TrackerParams& tp, const LiftParams& lp,
                                double match_threshold) {
  SimEvalResult res;
  res.detection_error = make_buckets();
  res.track_error = make_buckets();
  MultiObjectTracker tracker(tp);
  MotAccumulator acc(match_threshold);
  double step_us = 0.0;
  for (const auto& fr : frames) {
    std::vector<Detection> dets;
    for (const auto& b : fr.boxes) {
      const auto l = lift_detection(cfg.camera, b, cfg.pixel_std, lp, cfg.max_range + 20.0);
      if (!l) continue;
      dets.push_back({l->ground, l->cov, b.cls, 1.0f});
      if (b.gt_id >= 0) {
        for (const auto& g : fr.gt_world)
          if (g.id == b.gt_id) {
            const Eigen::Vector2d gt_ego = fr.world_from_ego.apply_inverse(g.pos);
            add_error(res.detection_error, gt_ego.norm(), (gt_ego - l->ground).norm());
          }
      }
    }
    const auto t0 = std::chrono::steady_clock::now();
    const auto out = tracker.step(dets, cfg.dt, fr.world_from_ego);
    step_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0)
                   .count();
    // Evaluate in the world frame. Without ego compensation the tracker's "world" is the
    // current ego frame, so map its outputs back with the true pose before scoring.
    std::vector<IdPoint> hyp;
    for (const auto& t : out)
      hyp.push_back({t.id, tp.ego_compensation ? t.pos : fr.world_from_ego.apply(t.pos)});
    acc.add_frame(fr.gt_world, hyp);
    for (const auto& g : fr.gt_world) {
      double best = 1e9;
      for (const auto& h : hyp) best = std::min(best, (g.pos - h.pos).norm());
      if (best <= match_threshold)
        add_error(res.track_error, fr.world_from_ego.apply_inverse(g.pos).norm(), best);
    }
  }
  finish(res.detection_error);
  finish(res.track_error);
  res.mot = acc.summary();
  res.mean_step_us = frames.empty() ? 0.0 : step_us / frames.size();
  return res;
}

}  // namespace rt3d
