#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cstdio>
#include <fstream>
#include <sstream>

#include "rt3d/kitti_io.hpp"

using namespace rt3d;

TEST_CASE("kitti: P2 parsing") {
  const std::string path = "test_calib_tmp.txt";
  {
    std::ofstream f(path);
    f << "P0: 7.215377e+02 0 6.095593e+02 0 0 7.215377e+02 1.728540e+02 0 0 0 1 0\n";
    f << "P2: 7.0e+02 0 6.0e+02 4.5e+01 0 7.1e+02 1.8e+02 -0.3 0 0 1 0.005\n";
  }
  const auto cam = read_kitti_calib(path);
  std::remove(path.c_str());
  REQUIRE(cam.fx == Catch::Approx(700.0));
  REQUIRE(cam.fy == Catch::Approx(710.0));
  REQUIRE(cam.cx == Catch::Approx(600.0));
  REQUIRE(cam.cy == Catch::Approx(180.0));
}

TEST_CASE("kitti: OXTS poses for a vehicle driving north") {
  // 1e-5 deg latitude ~ 1.11 m on the ground; Mercator y is scaled by cos(lat0) * sec(lat),
  // which is ~1 near the start.
  std::vector<std::vector<double>> rows;
  for (int k = 0; k < 5; ++k) rows.push_back({49.0 + 1e-5 * k, 8.4, 110, 0, 0, M_PI / 2});
  const auto poses = oxts_to_poses(rows);
  REQUIRE(poses.size() == 5);
  REQUIRE(poses[0].x == Catch::Approx(0.0).margin(1e-9));
  REQUIRE(poses[4].x == Catch::Approx(0.0).margin(1e-6));
  REQUIRE(poses[4].y == Catch::Approx(4 * 1.1132).epsilon(0.01));
  REQUIRE(poses[4].yaw == Catch::Approx(M_PI / 2));
}

TEST_CASE("kitti: tracking result row") {
  PinholeCamera cam;
  const auto s = format_kitti_track_row({3, 7, 0, 100, 150, 200, 220, 0.9f, {20.0, 2.0}}, cam);
  std::istringstream ss(s);
  int frame, id;
  std::string type;
  double trunc, occ, alpha, x1, y1, x2, y2, h, w, l, x, y, z, ry, score;
  ss >> frame >> id >> type >> trunc >> occ >> alpha >> x1 >> y1 >> x2 >> y2 >> h >> w >> l >> x >>
      y >> z >> ry >> score;
  REQUIRE(frame == 3);
  REQUIRE(id == 7);
  REQUIRE(type == "Car");
  REQUIRE(x2 == Catch::Approx(200));
  // Ego (20 fwd, 2 left) -> camera (x right = -2, y down = camera height, z = 20).
  REQUIRE(x == Catch::Approx(-2.0));
  REQUIRE(y == Catch::Approx(1.65));
  REQUIRE(z == Catch::Approx(20.0));
  REQUIRE(score == Catch::Approx(0.9));
}
