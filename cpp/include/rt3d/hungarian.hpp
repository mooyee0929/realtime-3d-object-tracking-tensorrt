// Minimum-cost assignment (Hungarian / Kuhn-Munkres with potentials, O(n^2 m)).
#pragma once

#include <Eigen/Dense>
#include <vector>

namespace rt3d {

// Solves min sum cost(i, assignment[i]) over a rectangular cost matrix (rows x cols).
// Returns, for every row, the assigned column or -1 if the row is unassigned (only possible
// when rows > cols). Entries >= `infeasible` are treated as forbidden: a pair whose cost is
// forbidden is reported as unassigned even if the solver had to use it.
std::vector<int> solve_assignment(const Eigen::MatrixXd& cost, double infeasible = 1e9);

}  // namespace rt3d
