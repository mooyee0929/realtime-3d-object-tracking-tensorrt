#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <numeric>
#include <random>

#include "rt3d/hungarian.hpp"

using rt3d::solve_assignment;

namespace {
// Brute force over all injective maps of the smaller side into the larger side.
double brute_force(const Eigen::MatrixXd& c) {
  const bool transpose = c.rows() > c.cols();
  const Eigen::MatrixXd a = transpose ? Eigen::MatrixXd(c.transpose()) : c;
  std::vector<int> cols(a.cols());
  std::iota(cols.begin(), cols.end(), 0);
  double best = 1e300;
  do {
    double s = 0;
    for (int i = 0; i < a.rows(); ++i) s += a(i, cols[i]);
    best = std::min(best, s);
  } while (std::next_permutation(cols.begin(), cols.end()));
  return best;
}
double cost_of(const Eigen::MatrixXd& c, const std::vector<int>& a) {
  double s = 0;
  for (size_t i = 0; i < a.size(); ++i)
    if (a[i] >= 0) s += c(i, a[i]);
  return s;
}
}  // namespace

TEST_CASE("hungarian: textbook 3x3") {
  Eigen::MatrixXd c(3, 3);
  c << 4, 1, 3, 2, 0, 5, 3, 2, 2;
  const auto a = solve_assignment(c);
  REQUIRE(a == std::vector<int>{1, 0, 2});
  REQUIRE(cost_of(c, a) == 5.0);
}

TEST_CASE("hungarian: matches brute force on random rectangular matrices") {
  std::mt19937 rng(7);
  std::uniform_real_distribution<double> u(0, 10);
  for (auto shape : {std::pair{5, 5}, {4, 7}, {7, 4}, {1, 6}, {6, 1}}) {
    for (int trial = 0; trial < 20; ++trial) {
      Eigen::MatrixXd c(shape.first, shape.second);
      for (int i = 0; i < c.rows(); ++i)
        for (int j = 0; j < c.cols(); ++j) c(i, j) = u(rng);
      const auto a = solve_assignment(c);
      // Every row assigned when rows <= cols, columns distinct.
      std::vector<int> used;
      for (int x : a)
        if (x >= 0) used.push_back(x);
      std::sort(used.begin(), used.end());
      REQUIRE(std::adjacent_find(used.begin(), used.end()) == used.end());
      REQUIRE(static_cast<long>(used.size()) == std::min(c.rows(), c.cols()));
      REQUIRE(std::abs(cost_of(c, a) - brute_force(c)) < 1e-9);
    }
  }
}

TEST_CASE("hungarian: forbidden pairs are reported unassigned") {
  Eigen::MatrixXd c(2, 2);
  c << 1, 1e9, 1e9, 1e9;
  const auto a = solve_assignment(c, 1e9);
  REQUIRE(a[0] == 0);
  REQUIRE(a[1] == -1);
}

TEST_CASE("hungarian: empty inputs") {
  REQUIRE(solve_assignment(Eigen::MatrixXd(0, 3)).empty());
  REQUIRE(solve_assignment(Eigen::MatrixXd(2, 0)) == std::vector<int>{-1, -1});
}
