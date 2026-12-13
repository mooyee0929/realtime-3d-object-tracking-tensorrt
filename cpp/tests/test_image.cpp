#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "rt3d/image.hpp"

using namespace rt3d;

TEST_CASE("preprocess: identity size keeps pixels, CHW order, [0,1] scale") {
  ImageU8 img;
  img.width = 2;
  img.height = 1;
  img.data = {255, 0, 0, 0, 51, 102};
  std::vector<float> out(6);
  preprocess_bilinear_chw(img, 2, 1, out.data());
  REQUIRE(out[0] == Catch::Approx(1.0f));   // R plane
  REQUIRE(out[1] == Catch::Approx(0.0f));
  REQUIRE(out[3] == Catch::Approx(0.2f));   // G plane, pixel 1
  REQUIRE(out[5] == Catch::Approx(0.4f));   // B plane, pixel 1
}

TEST_CASE("preprocess: 2x upsampling uses half-pixel centres (cv2.INTER_LINEAR grid)") {
  ImageU8 img;
  img.width = 2;
  img.height = 1;
  img.data = {0, 0, 0, 200, 200, 200};
  std::vector<float> out(3 * 4);
  preprocess_bilinear_chw(img, 4, 1, out.data());
  // src x = (dst + 0.5) / 2 - 0.5 -> -0.25 (clamped 0), 0.25, 0.75, 1.25 (clamped to edge)
  REQUIRE(out[0] * 255 == Catch::Approx(0.0).margin(1e-4));
  REQUIRE(out[1] * 255 == Catch::Approx(50.0).margin(1e-3));
  REQUIRE(out[2] * 255 == Catch::Approx(150.0).margin(1e-3));
  REQUIRE(out[3] * 255 == Catch::Approx(200.0).margin(1e-3));
}
