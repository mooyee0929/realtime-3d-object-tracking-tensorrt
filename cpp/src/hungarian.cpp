#include "rt3d/hungarian.hpp"

#include <algorithm>
#include <limits>

namespace rt3d {

namespace {
// Classic potentials formulation for n <= m (rows <= cols), 1-indexed internally.
std::vector<int> solve_rows_le_cols(const Eigen::MatrixXd& a) {
  const int n = static_cast<int>(a.rows()), m = static_cast<int>(a.cols());
  const double inf = std::numeric_limits<double>::infinity();
  std::vector<double> u(n + 1, 0.0), v(m + 1, 0.0), minv(m + 1);
  std::vector<int> p(m + 1, 0), way(m + 1, 0);
  std::vector<char> used(m + 1);
  for (int i = 1; i <= n; ++i) {
    p[0] = i;
    int j0 = 0;
    std::fill(minv.begin(), minv.end(), inf);
    std::fill(used.begin(), used.end(), 0);
    do {
      used[j0] = 1;
      const int i0 = p[j0];
      double delta = inf;
      int j1 = 0;
      for (int j = 1; j <= m; ++j) {
        if (used[j]) continue;
        const double cur = a(i0 - 1, j - 1) - u[i0] - v[j];
        if (cur < minv[j]) {
          minv[j] = cur;
          way[j] = j0;
        }
        if (minv[j] < delta) {
          delta = minv[j];
          j1 = j;
        }
      }
      for (int j = 0; j <= m; ++j) {
        if (used[j]) {
          u[p[j]] += delta;
          v[j] -= delta;
        } else {
          minv[j] -= delta;
        }
      }
      j0 = j1;
    } while (p[j0] != 0);
    do {
      const int j1 = way[j0];
      p[j0] = p[j1];
      j0 = j1;
    } while (j0);
  }
  std::vector<int> row_to_col(n, -1);
  for (int j = 1; j <= m; ++j)
    if (p[j] != 0) row_to_col[p[j] - 1] = j - 1;
  return row_to_col;
}
}  // namespace

std::vector<int> solve_assignment(const Eigen::MatrixXd& cost, double infeasible) {
  const int n = static_cast<int>(cost.rows()), m = static_cast<int>(cost.cols());
  std::vector<int> result(n, -1);
  if (n == 0 || m == 0) return result;
  // Clamp forbidden entries to a finite large value so the solver stays numerically sane.
  Eigen::MatrixXd c = cost.cwiseMin(infeasible);
  if (n <= m) {
    result = solve_rows_le_cols(c);
  } else {
    const std::vector<int> col_to_row = solve_rows_le_cols(c.transpose());
    for (int j = 0; j < m; ++j)
      if (col_to_row[j] >= 0) result[col_to_row[j]] = j;
  }
  for (int i = 0; i < n; ++i)
    if (result[i] >= 0 && cost(i, result[i]) >= infeasible) result[i] = -1;
  return result;
}

}  // namespace rt3d
