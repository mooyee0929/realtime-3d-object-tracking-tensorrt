#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>

#include "rt3d/postprocess.hpp"

using namespace rt3d;

TEST_CASE("postprocess: top-k over query x class with box conversion") {
  // 3 queries x 2 classes.
  const float logits[] = {-5, 2, 1, -5, 3, 0.5f};
  const float boxes[] = {0.5f, 0.5f, 0.2f, 0.4f, 0.1f, 0.1f, 0.1f, 0.1f, 0.9f, 0.9f, 0.2f, 0.2f};
  const auto d = postprocess_rtdetr(logits, boxes, 3, 2, 100, 200, 2, 0.5f);
  REQUIRE(d.size() == 2);
  REQUIRE(d[0].label == 0);  // query 2, class 0 (logit 3)
  REQUIRE(d[0].score == Catch::Approx(1.0 / (1.0 + std::exp(-3.0))));
  REQUIRE(d[0].x1 == Catch::Approx(80.0f));
  REQUIRE(d[0].y2 == Catch::Approx(200.0f));
  REQUIRE(d[1].label == 1);  // query 0, class 1 (logit 2)
  REQUIRE(d[1].x1 == Catch::Approx(40.0f));
  REQUIRE(d[1].y1 == Catch::Approx(60.0f));
}

TEST_CASE("postprocess: score threshold") {
  const float logits[] = {-1, -2};
  const float boxes[] = {0.5f, 0.5f, 0.1f, 0.1f};
  REQUIRE(postprocess_rtdetr(logits, boxes, 1, 2, 10, 10, 10, 0.5f).empty());
  REQUIRE(postprocess_rtdetr(logits, boxes, 1, 2, 10, 10, 10, 0.1f).size() == 2);
}
