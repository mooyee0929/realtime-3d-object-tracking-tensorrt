#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdio>
#include <fstream>

#include "rt3d/lidar.hpp"

using namespace rt3d;

namespace {

// KITTI-like extrinsics: Velodyne (x fwd, y left, z up) 1.73 m above the ground, camera
// (x right, y down, z fwd) 0.08 m lower and 0.27 m behind it.
LidarCalib synthetic_calib() {
  LidarCalib c;
  c.Tr_velo_cam << 0, -1, 0, 0,  //
      0, 0, -1, -0.08,           //
      1, 0, 0, -0.27;
  PinholeCamera cam;
  c.P2 << cam.fx, 0, cam.cx, 0,  //
      0, cam.fy, cam.cy, 0,      //
      0, 0, 1, 0;
  return c;
}

Eigen::Vector4f at_elevation(double deg, double range = 20.0) {
  const double e = deg * M_PI / 180.0;
  return {static_cast<float>(range * std::cos(e)), 0.0f, static_cast<float>(range * std::sin(e)),
          0.0f};
}

}  // namespace

TEST_CASE("lidar: calibration parsing in tracking and object spellings") {
  const std::string path = "test_lidar_calib_tmp.txt";
  for (const bool object_style : {false, true}) {
    {
      std::ofstream f(path);
      f << "P2: 700 0 600 45 0 710 180 0 0 0 1 0.005\n";
      f << (object_style ? "R0_rect: " : "R_rect ") << "1 0 0 0 0.9 0 0 0 1\n";
      f << (object_style ? "Tr_velo_to_cam: " : "Tr_velo_cam ") << "0 -1 0 0.1 0 0 -1 0.2 1 0 0 0.3\n";
    }
    const LidarCalib c = read_lidar_calib(path);
    REQUIRE(c.P2(0, 3) == Catch::Approx(45));
    REQUIRE(c.R_rect(1, 1) == Catch::Approx(0.9));
    REQUIRE(c.Tr_velo_cam(2, 3) == Catch::Approx(0.3));
    const Eigen::Vector3d r = c.velo_to_rect({10, 2, 1});
    REQUIRE(r.x() == Catch::Approx(-2 + 0.1));
    REQUIRE(r.y() == Catch::Approx(0.9 * (-1 + 0.2)));
    REQUIRE(r.z() == Catch::Approx(10 + 0.3));
  }
  std::remove(path.c_str());
}

TEST_CASE("lidar: velodyne bin round trip") {
  const std::string path = "test_velo_tmp.bin";
  const std::vector<Eigen::Vector4f> pts = {{1, 2, 3, 0.5f}, {-4, 5.5f, -6, 0.25f}};
  {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(pts.data()), sizeof(float) * 8);
  }
  const auto back = read_velodyne_bin(path);
  std::remove(path.c_str());
  REQUIRE(back.size() == 2);
  REQUIRE(back[1].y() == 5.5f);
  REQUIRE(back[1].w() == 0.25f);
}

TEST_CASE("lidar: HDL-64 ring binning and beam reduction") {
  REQUIRE(hdl64_ring(at_elevation(2.0).head<3>()) == 0);
  REQUIRE(hdl64_ring(at_elevation(-8.33).head<3>()) == 31);
  REQUIRE(hdl64_ring(at_elevation(-8.83).head<3>()) == 32);
  REQUIRE(hdl64_ring(at_elevation(-24.33).head<3>()) == 63);
  int prev = -1;
  for (double e = 2.5; e > -25.0; e -= 0.05) {
    const int r = hdl64_ring(at_elevation(e).head<3>());
    REQUIRE(r >= prev);  // monotone from top to bottom
    prev = r;
  }
  // One point per nominal laser elevation: every ring is hit once, and reduction keeps 1/k.
  std::vector<Eigen::Vector4f> scan;
  for (int i = 0; i < 32; ++i) scan.push_back(at_elevation(2.0 - i * 10.33 / 31.0));
  for (int i = 0; i < 32; ++i) scan.push_back(at_elevation(-8.83 - i * 0.5));
  std::vector<int> seen(64, 0);
  for (const auto& p : scan) ++seen[hdl64_ring(p.head<3>())];
  for (int r = 0; r < 64; ++r) REQUIRE(seen[r] == 1);
  for (int beams : {64, 32, 16}) {
    int kept = 0;
    for (const auto& p : scan) kept += keep_ring(hdl64_ring(p.head<3>()), beams);
    REQUIRE(kept == beams);
  }
}

TEST_CASE("lidar: projection keeps in-image points in front of the camera") {
  const LidarCalib c = synthetic_calib();
  PinholeCamera cam;
  const std::vector<Eigen::Vector4f> scan = {
      {20, 0, -0.5f, 0},   // ahead: in image
      {-20, 0, -0.5f, 0},  // behind
      {20, 30, -0.5f, 0},  // far left: outside the image
      {0.5f, 0, 0, 0}};    // too close (depth 0.23 m)
  const auto pts = project_scan(scan, c, cam.width, cam.height);
  REQUIRE(pts.size() == 1);
  REQUIRE(pts[0].cam.z() == Catch::Approx(20 - 0.27));
  REQUIRE(pts[0].u == Catch::Approx(cam.cx));
  REQUIRE(pts[0].v == Catch::Approx(cam.cy + cam.fy * (0.5 - 0.08) / (20 - 0.27)));
}

TEST_CASE("lidar: box lifting picks the near cluster and ignores ground and background") {
  const LidarCalib c = synthetic_calib();
  PinholeCamera cam;
  std::vector<Eigen::Vector4f> scan;
  const double ground = -1.73;
  for (double y = -0.8; y <= 0.8001; y += 0.05)  // rear face of a car, 20 m ahead
    for (double z = ground + 0.35; z <= ground + 1.45; z += 0.05)
      scan.push_back({20, static_cast<float>(y), static_cast<float>(z), 0});
  for (double y = -3; y <= 3; y += 0.05)  // wall 20 m behind the car, visible around it
    for (double z = ground + 0.35; z <= ground + 2.5; z += 0.05)
      scan.push_back({40, static_cast<float>(y), static_cast<float>(z), 0});
  for (double x = 15; x <= 30; x += 0.1)  // ground returns under the box
    for (double y = -1; y <= 1; y += 0.1)
      scan.push_back({static_cast<float>(x), static_cast<float>(y), static_cast<float>(ground), 0});
  const auto pts = project_scan(scan, c, cam.width, cam.height);

  // 2-D box of the car face (camera depth 19.73 m), slightly enlarged like a detector box.
  const double zc = 20 - 0.27;
  const double x1 = cam.cx - cam.fx * 0.9 / zc, x2 = cam.cx + cam.fx * 0.9 / zc;
  // Face top at 1.45 m above the ground = camera y 0.20; the ground is at camera y 1.65.
  const double y1 = cam.cy + cam.fy * 0.20 / zc - 5, y2 = cam.cy + cam.fy * 1.65 / zc;
  LidarLiftParams lp;
  const LidarLift l = lift_box_lidar(cam, pts, x1, y1, x2, y2, 0, lp);
  REQUIRE(l.lifted.has_value());
  REQUIRE(l.n_cluster >= lp.min_points);
  REQUIRE(l.n_in_box > l.n_cluster);  // wall points behind the car were in the box
  // Cluster mean at the face (ego x = camera depth), pushed back by the car offset.
  REQUIRE(l.lifted->ground.x() == Catch::Approx(zc + lp.center_offset_car).margin(0.05));
  REQUIRE(l.lifted->ground.y() == Catch::Approx(0.0).margin(0.05));
  // Covariance: along-ray (x) and across-ray (y) noise from the parameters.
  REQUIRE(l.lifted->cov(0, 0) == Catch::Approx(lp.std_along_car * lp.std_along_car));
  REQUIRE(l.lifted->cov(1, 1) == Catch::Approx(lp.std_across_car * lp.std_across_car));

  // Too few points: no estimate (late fusion then falls back to the camera).
  LidarLiftParams strict = lp;
  strict.min_points = 100000;
  REQUIRE_FALSE(lift_box_lidar(cam, pts, x1, y1, x2, y2, 0, strict).lifted.has_value());
  // A box over empty sky has no points at all.
  REQUIRE(lift_box_lidar(cam, pts, 10, 0, 60, 20, 0, lp).n_in_box == 0);
}

namespace {

// Vertical face of a car at forward distance x (Velodyne frame), spanning lateral [y0, y1].
void add_face(std::vector<Eigen::Vector4f>& scan, double x, double y0, double y1) {
  for (double y = y0; y <= y1 + 1e-6; y += 0.05)
    for (double z = -1.73 + 0.35; z <= -1.73 + 1.45; z += 0.05)
      scan.push_back({static_cast<float>(x), static_cast<float>(y), static_cast<float>(z), 0});
}

}  // namespace

TEST_CASE("lidar: mode clustering ignores road points in front of the object") {
  const LidarCalib c = synthetic_calib();
  PinholeCamera cam;
  std::vector<Eigen::Vector4f> scan;
  add_face(scan, 20, -0.8, 0.8);
  // A road rising 0.4 m above the flat-ground model between 8 and 19 m: sparse returns that
  // pass the ground-clearance filter and are nearer than the car.
  for (double x = 8; x <= 19; x += 0.25)
    for (double y = -0.6; y <= 0.6; y += 0.3)
      scan.push_back({static_cast<float>(x), static_cast<float>(y), static_cast<float>(-1.73 + 0.4), 0});
  const auto pts = project_scan(scan, c, cam.width, cam.height);
  const double zc = 20 - 0.27;
  // Box down to the image row of the road at 8 m, so the road points are inside it.
  const double x1 = cam.cx - cam.fx * 0.9 / zc, x2 = cam.cx + cam.fx * 0.9 / zc;
  const double y1 = cam.cy + cam.fy * 0.20 / zc - 5, y2 = cam.cy + cam.fy * 1.33 / (8 - 0.27);
  LidarLiftParams lp;
  lp.center_offset_car = 0;
  lp.cluster = LidarCluster::Near;
  const auto near = lift_box_lidar(cam, pts, x1, y1, x2, y2, 0, lp);
  lp.cluster = LidarCluster::Mode;
  const auto mode = lift_box_lidar(cam, pts, x1, y1, x2, y2, 0, lp);
  REQUIRE(near.lifted.has_value());
  REQUIRE(mode.lifted.has_value());
  REQUIRE(near.lifted->ground.x() < zc - 1.0);  // pulled towards the road
  REQUIRE(mode.lifted->ground.x() == Catch::Approx(zc).margin(0.05));
}

TEST_CASE("lidar: extent offset tells rear views from side views") {
  const LidarCalib c = synthetic_calib();
  PinholeCamera cam;
  LidarLiftParams lp;
  lp.center_offset_car = 0;
  lp.offset_model = LidarOffset::Extent;
  const double zc = 20 - 0.27;
  for (const bool side : {false, true}) {
    const double half = side ? lp.car_length / 2 : lp.car_width / 2;
    std::vector<Eigen::Vector4f> scan;
    add_face(scan, 20, -half, half);  // visible face across the ray: rear (W) or side (L)
    const auto pts = project_scan(scan, c, cam.width, cam.height);
    const double x1 = cam.cx - cam.fx * (half + 0.2) / zc, x2 = cam.cx + cam.fx * (half + 0.2) / zc;
    const double y1 = cam.cy + cam.fy * 0.20 / zc - 5, y2 = cam.cy + cam.fy * 1.65 / zc;
    LidarLiftParams wide = lp;
    wide.shrink = 0.0;  // keep the full visible extent
    const auto l = lift_box_lidar(cam, pts, x1, y1, x2, y2, 0, wide);
    REQUIRE(l.lifted.has_value());
    const double behind = side ? lp.car_width / 2 : lp.car_length / 2;
    // 5-95% quantiles shorten the extent slightly: allow 0.25 m.
    REQUIRE(l.lifted->ground.x() == Catch::Approx(zc + behind).margin(0.25));
    REQUIRE(l.lifted->ground.y() == Catch::Approx(0.0).margin(0.05));
  }
}

TEST_CASE("lidar: late fusion with a consistency check against the camera") {
  LiftedPoint cam_est{{20.0, 0.0}, Eigen::Matrix2d::Identity()};
  LiftedPoint near_lidar{{20.8, 0.2}, 0.01 * Eigen::Matrix2d::Identity()};
  LiftedPoint occluder{{12.0, 0.0}, 0.01 * Eigen::Matrix2d::Identity()};
  LidarLiftParams lp;  // no check: LiDAR whenever available
  bool used = false;
  REQUIRE(late_fusion(occluder, cam_est, lp, &used)->ground.x() == 12.0);
  REQUIRE(used);
  lp.check_rel = 0.2;  // tolerance max(1 m, 0.2 * 20 m) = 4 m
  REQUIRE(late_fusion(near_lidar, cam_est, lp, &used)->ground.x() == 20.8);
  REQUIRE(used);
  REQUIRE(late_fusion(occluder, cam_est, lp, &used)->ground.x() == 20.0);
  REQUIRE_FALSE(used);
  REQUIRE(late_fusion(std::nullopt, cam_est, lp, &used)->ground.x() == 20.0);
  REQUIRE_FALSE(used);
  REQUIRE(late_fusion(occluder, std::nullopt, lp, &used)->ground.x() == 12.0);  // nothing to check
  REQUIRE_FALSE(late_fusion(std::nullopt, std::nullopt, lp).has_value());
}
