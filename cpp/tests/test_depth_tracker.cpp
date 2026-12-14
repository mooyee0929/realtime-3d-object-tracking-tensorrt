// Dense-depth point source and the two-stage (ByteTrack-style) / IoU association.
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>

#include "rt3d/depth_map.hpp"
#include "rt3d/tracker.hpp"

using namespace rt3d;
using Catch::Approx;

namespace {

void write_depth(const std::string& path, int n, int h, int w, int step, double depth_m) {
  std::ofstream f(path, std::ios::binary);
  f.write("RT3DDEP1", 8);
  const int32_t hdr[6] = {n, h, w, step, 100, 0};
  f.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
  const int gh = (h + step - 1) / step, gw = (w + step - 1) / step;
  for (int k = 0; k < n * gh * gw; ++k) {
    const uint16_t v = static_cast<uint16_t>(depth_m * 100 + 0.5);
    f.write(reinterpret_cast<const char*>(&v), 2);
  }
}

Detection det(double x, double y, float score = 0.9f, bool low = false) {
  Detection d{{x, y}, 0.04 * Eigen::Matrix2d::Identity(), 0, score};
  d.low = low;
  d.box = Eigen::Vector4d(100, 100, 150, 140);
  return d;
}

}  // namespace

TEST_CASE("depth map: points reproject to their pixel and carry the camera-2 offset") {
  const std::string path = "test_depth_map.u16";
  write_depth(path, 2, 10, 12, 2, 15.0);
  const DepthSequence ds(path);
  REQUIRE(ds.frames() == 2);
  LidarCalib c;
  // Camera 2 sits 0.06 m right of camera 0: P2[:, 3] = K * (0.06, 0, 0) (KITTI sign).
  const double fx = 700, cx = 6, cy = 5;
  c.P2 << fx, 0, cx, fx * 0.06,  //
      0, fx, cy, 0,              //
      0, 0, 1, 0;
  const auto pts = ds.points(1, c);
  REQUIRE(pts.size() == 30);  // 5 x 6 grid
  for (const auto& p : pts) {
    REQUIRE(p.cam.z() == Approx(15.0));
    const Eigen::Vector3d h = c.P2.leftCols<3>() * p.cam + c.P2.col(3);
    REQUIRE(h.x() / h.z() == Approx(p.u).margin(1e-9));
    REQUIRE(h.y() / h.z() == Approx(p.v).margin(1e-9));
  }
  REQUIRE(ds.points(2, c).empty());
  std::remove(path.c_str());
}

TEST_CASE("tracker: low-score detections extend confirmed tracks but never start one") {
  TrackerParams p;
  p.min_hits = 2;
  p.output_coasting = 0;
  MultiObjectTracker t(p);
  t.step({det(10, 0)}, 0.1, {});
  auto out = t.step({det(10.5, 0)}, 0.1, {});
  REQUIRE(out.size() == 1);
  const int id = out[0].id;
  out = t.step({det(11.0, 0, 0.2f, true)}, 0.1, {});
  REQUIRE(out.size() == 1);
  REQUIRE(out[0].id == id);
  // A low-score detection far from every track is dropped, not born.
  t.step({det(11.5, 0), det(40, 10, 0.2f, true)}, 0.1, {});
  REQUIRE(t.tracks().size() == 1);
}

TEST_CASE("tracker: IoU gate forbids pairs whose image boxes do not overlap") {
  TrackerParams p;
  p.iou_gate = 0.3;
  MultiObjectTracker t(p);
  t.step({det(10, 0)}, 0.1, {});
  Detection far = det(10.1, 0);
  far.box = Eigen::Vector4d(400, 100, 450, 140);
  t.step({far}, 0.1, {});
  // Not associated: the old tentative track died and a new one was born.
  REQUIRE(t.tracks().size() == 1);
  REQUIRE(t.tracks()[0].id == 1);
  REQUIRE(box_iou(Eigen::Vector4d(0, 0, 2, 2), Eigen::Vector4d(1, 1, 3, 3)) == Approx(1.0 / 7.0));
}
