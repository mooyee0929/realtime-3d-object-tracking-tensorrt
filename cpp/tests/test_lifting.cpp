#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "rt3d/lifting.hpp"

using namespace rt3d;

TEST_CASE("lifting: ground point -> pixel -> ground round trip") {
  for (double pitch : {0.0, 0.03, -0.02}) {
    PinholeCamera cam;
    cam.pitch = pitch;
    for (Eigen::Vector2d g : {Eigen::Vector2d(8, 0), Eigen::Vector2d(25, -4), Eigen::Vector2d(55, 9)}) {
      const auto uv = cam.project(ground_to_camera(cam, g));
      REQUIRE(uv);
      const auto l = lift_ground_pixel(cam, *uv, 1.0, 1.0);
      REQUIRE(l);
      INFO("pitch " << pitch << " g " << g.transpose() << " got " << l->ground.transpose());
      REQUIRE((l->ground - g).norm() < 1e-6);
    }
  }
}

TEST_CASE("lifting: pixels at or above the horizon do not lift") {
  PinholeCamera cam;
  REQUIRE_FALSE(lift_ground_pixel(cam, {600, cam.cy}, 1, 1));
  REQUIRE_FALSE(lift_ground_pixel(cam, {600, cam.cy - 20}, 1, 1));
}

TEST_CASE("lifting: depth uncertainty grows quadratically with range") {
  PinholeCamera cam;
  auto sigma_x = [&](double x) {
    const auto uv = cam.project(ground_to_camera(cam, {x, 0}));
    return std::sqrt(lift_ground_pixel(cam, *uv, 1.0, 1.0, 200.0)->cov(0, 0));
  };
  // Z = f h / (v - cy) -> dZ/dv = -Z^2 / (f h).
  const double expected = 40.0 * 40.0 / (cam.fy * cam.height_above_ground);
  REQUIRE(sigma_x(40) == Catch::Approx(expected).epsilon(0.02));
  REQUIRE(sigma_x(40) / sigma_x(10) == Catch::Approx(16.0).epsilon(0.05));
}

TEST_CASE("lifting: camera <-> ego frames are inverse") {
  PinholeCamera cam;
  cam.pitch = 0.04;
  const Eigen::Vector2d g(12, 3);
  const Eigen::Vector3d e = camera_to_ego(cam, ground_to_camera(cam, g));
  REQUIRE((e.head<2>() - g).norm() < 1e-9);
  REQUIRE(std::abs(e.z()) < 1e-9);
}

TEST_CASE("lifting: box bottom lifts to the near face, offset moves it back") {
  PinholeCamera cam;
  // A box whose bottom edge touches the ground 20 m ahead.
  const auto bottom = cam.project(ground_to_camera(cam, {20, 0}));
  const auto l0 = lift_box(cam, bottom->x() - 30, bottom->y() - 40, bottom->x() + 30, bottom->y(),
                           1.0, 0.0);
  const auto l1 = lift_box(cam, bottom->x() - 30, bottom->y() - 40, bottom->x() + 30, bottom->y(),
                           1.0, 2.0);
  REQUIRE(l0->ground.x() == Catch::Approx(20.0).margin(1e-6));
  REQUIRE(l1->ground.x() == Catch::Approx(22.0).margin(1e-6));
}
