#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "rt3d/metrics.hpp"

using namespace rt3d;

TEST_CASE("metrics: perfect tracking") {
  MotAccumulator acc(1.0);
  for (int f = 0; f < 10; ++f)
    acc.add_frame({{0, {f * 1.0, 0}}, {1, {f * 1.0, 5}}}, {{7, {f * 1.0, 0.1}}, {8, {f * 1.0, 5}}});
  const auto s = acc.summary();
  REQUIRE(s.mota == Catch::Approx(1.0));
  REQUIRE(s.idf1 == Catch::Approx(1.0));
  REQUIRE(s.id_switches == 0);
  REQUIRE(s.motp == Catch::Approx(0.05));
  REQUIRE(s.mostly_tracked == 2);
}

TEST_CASE("metrics: an identity switch") {
  MotAccumulator acc(1.0);
  for (int f = 0; f < 10; ++f) acc.add_frame({{0, {0, 0}}}, {{f < 5 ? 1 : 2, {0, 0}}});
  const auto s = acc.summary();
  REQUIRE(s.id_switches == 1);
  REQUIRE(s.mota == Catch::Approx(0.9));
  // Best one-to-one id map covers 5 of 10 frames: IDF1 = 2*5 / (10 + 10).
  REQUIRE(s.idf1 == Catch::Approx(0.5));
}

TEST_CASE("metrics: misses and false positives") {
  MotAccumulator acc(1.0);
  acc.add_frame({{0, {0, 0}}}, {});
  acc.add_frame({{0, {0, 0}}}, {{3, {5, 5}}});
  const auto s = acc.summary();
  REQUIRE(s.fn == 2);
  REQUIRE(s.fp == 1);
  REQUIRE(s.mota == Catch::Approx(1.0 - 3.0 / 2.0));
  REQUIRE(s.mostly_lost == 1);
}

TEST_CASE("metrics: previous correspondences are kept when still valid") {
  MotAccumulator acc(2.0);
  acc.add_frame({{0, {0, 0}}}, {{1, {0, 0}}});
  // Hypothesis 2 is closer, but 1 is still within the threshold: no switch.
  acc.add_frame({{0, {0, 0}}}, {{1, {1.5, 0}}, {2, {0.1, 0}}});
  const auto s = acc.summary();
  REQUIRE(s.id_switches == 0);
  REQUIRE(s.fp == 1);
}
