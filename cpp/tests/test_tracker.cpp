#include <catch2/catch_test_macros.hpp>
#include <map>
#include <random>
#include <set>

#include "rt3d/tracker.hpp"

using namespace rt3d;

namespace {
Detection det(double x, double y, int cls = 0, double var = 0.04) {
  return Detection{{x, y}, var * Eigen::Matrix2d::Identity(), cls, 1.0f};
}
}  // namespace

TEST_CASE("tracker: confirmation after min_hits and deletion after max_misses") {
  TrackerParams p;
  p.min_hits = 3;
  p.max_misses = 2;
  p.output_coasting = 0;
  MultiObjectTracker t(p);
  REQUIRE(t.step({det(10, 0)}, 0.1, {}).empty());
  REQUIRE(t.step({det(10.5, 0)}, 0.1, {}).empty());
  auto out = t.step({det(11, 0)}, 0.1, {});
  REQUIRE(out.size() == 1);
  const int id = out[0].id;
  // Coast through two misses, then re-acquire with the same id.
  REQUIRE(t.step({}, 0.1, {}).empty());
  REQUIRE(t.step({}, 0.1, {}).empty());
  out = t.step({det(12.5, 0)}, 0.1, {});
  REQUIRE(out.size() == 1);
  REQUIRE(out[0].id == id);
  // Three misses in a row deletes it.
  for (int k = 0; k < 3; ++k) t.step({}, 0.1, {});
  REQUIRE(t.tracks().empty());
}

TEST_CASE("tracker: tentative tracks die on the first miss") {
  MultiObjectTracker t(TrackerParams{});
  t.step({det(5, 5)}, 0.1, {});
  REQUIRE(t.tracks().size() == 1);
  t.step({}, 0.1, {});
  REQUIRE(t.tracks().empty());
}

TEST_CASE("tracker: two parallel targets keep their ids under noise") {
  std::mt19937 rng(5);
  std::normal_distribution<double> n(0, 0.15);
  TrackerParams p;
  MultiObjectTracker t(p);
  std::map<int, std::set<int>> ids_per_target;
  for (int k = 0; k < 100; ++k) {
    const double x = 10 + 0.8 * k;
    auto out = t.step({det(x + n(rng), 2.0 + n(rng)), det(x + n(rng), -2.0 + n(rng))}, 0.1, {});
    for (const auto& s : out) ids_per_target[s.pos.y() > 0 ? 0 : 1].insert(s.id);
  }
  REQUIRE(ids_per_target[0].size() == 1);
  REQUIRE(ids_per_target[1].size() == 1);
}

TEST_CASE("tracker: classes never associate with each other") {
  MultiObjectTracker t(TrackerParams{});
  t.step({det(10, 0, 0)}, 0.1, {});
  t.step({det(10, 0, 1)}, 0.1, {});
  // Car track died (missed), pedestrian track born.
  const auto all = t.tracks();
  REQUIRE(all.size() == 1);
  REQUIRE(all[0].cls == 1);
}

TEST_CASE("tracker: ego-motion compensation keeps static objects static") {
  // Ego drives forward and turns; a static object is observed in the ego frame.
  const Eigen::Vector2d obj_world(30, 5);
  auto run = [&](bool comp) {
    TrackerParams p;
    p.ego_compensation = comp;
    p.noise.accel_std = 0.5;
    MultiObjectTracker t(p);
    Pose2 ego{};
    std::set<int> ids;
    double max_speed = 0;
    for (int k = 0; k < 40; ++k) {
      ego.x += 1.0 * std::cos(ego.yaw);
      ego.y += 1.0 * std::sin(ego.yaw);
      ego.yaw += 0.03;
      const Eigen::Vector2d e = ego.apply_inverse(obj_world);
      for (const auto& s : t.step({det(e.x(), e.y())}, 0.1, ego)) {
        ids.insert(s.id);
        if (k > 10) max_speed = std::max(max_speed, s.vel.norm());
      }
    }
    return std::pair{ids.size(), max_speed};
  };
  const auto [ids_on, v_on] = run(true);
  const auto [ids_off, v_off] = run(false);
  REQUIRE(ids_on == 1);
  REQUIRE(v_on < 0.5);   // static in the world frame
  REQUIRE(v_off > 5.0);  // apparent motion = ego speed (10 m/s)
}

TEST_CASE("tracker: Mahalanobis gate rejects far detections") {
  TrackerParams p;
  p.min_hits = 1;
  MultiObjectTracker t(p);
  for (int k = 0; k < 10; ++k) t.step({det(10, 0)}, 0.1, {});
  const int id = t.tracks()[0].id;
  // A detection 5 m away is outside the 99% gate: the old track misses, a new one is born.
  t.step({det(15, 0)}, 0.1, {});
  const auto all = t.tracks();
  REQUIRE(all.size() == 2);
  REQUIRE(all[0].id == id);
  REQUIRE(all[0].misses == 1);
}

TEST_CASE("tracker: reports which detection updated each track") {
  TrackerParams p;
  p.min_hits = 1;
  MultiObjectTracker t(p);
  t.step({det(10, 0), det(20, 5)}, 0.1, {});
  const auto out = t.step({det(20.1, 5), det(10.1, 0)}, 0.1, {});
  REQUIRE(out.size() == 2);
  for (const auto& s : out) REQUIRE(s.det_index == (s.pos.x() > 15 ? 0 : 1));
}
