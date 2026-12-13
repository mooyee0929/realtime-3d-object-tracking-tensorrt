#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cstdlib>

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

TEST_CASE("image: zip members load like files") {
  if (std::system("command -v zip >/dev/null 2>&1") != 0) SKIP("zip not installed");
  ImageU8 img;
  img.width = 3;
  img.height = 2;
  img.data = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18};
  std::system("rm -rf zip_test_tmp && mkdir -p zip_test_tmp/seq");
  save_png("zip_test_tmp/seq/000000.png", img);
  REQUIRE(std::system("cd zip_test_tmp && zip -q -r a.zip seq") == 0);
  const ImageU8 a = load_rgb("zip_test_tmp/a.zip::seq/000000.png");
  REQUIRE(a.width == 3);
  REQUIRE(a.data == img.data);
  REQUIRE_THROWS(load_rgb("zip_test_tmp/a.zip::seq/missing.png"));
  std::system("rm -rf zip_test_tmp");
}
