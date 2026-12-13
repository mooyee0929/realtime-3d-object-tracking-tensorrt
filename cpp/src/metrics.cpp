#include "rt3d/metrics.hpp"

#include <set>

#include "rt3d/hungarian.hpp"

namespace rt3d {

void MotAccumulator::add_frame(const std::vector<IdPoint>& gt, const std::vector<IdPoint>& hyp) {
  ++frames_;
  gt_ += static_cast<int>(gt.size());
  hyp_ += static_cast<int>(hyp.size());
  for (const auto& g : gt) ++gt_len_[g.id];
  for (const auto& h : hyp) ++hyp_len_[h.id];

  const double thr2 = thr_ * thr_;
  // IDF1 bookkeeping: every (gt, hyp) pair within the threshold counts, independent of the
  // per-frame CLEAR matching.
  for (const auto& g : gt)
    for (const auto& h : hyp)
      if ((g.pos - h.pos).squaredNorm() <= thr2) ++pair_counts_[{g.id, h.id}];

  // CLEAR-MOT: keep last frame's correspondences when still valid, then Hungarian on the rest.
  std::vector<int> gt_to_hyp(gt.size(), -1);
  std::vector<char> hyp_taken(hyp.size(), 0);
  for (size_t i = 0; i < gt.size(); ++i) {
    auto it = last_match_.find(gt[i].id);
    if (it == last_match_.end()) continue;
    for (size_t j = 0; j < hyp.size(); ++j) {
      if (hyp_taken[j] || hyp[j].id != it->second) continue;
      if ((gt[i].pos - hyp[j].pos).squaredNorm() <= thr2) {
        gt_to_hyp[i] = static_cast<int>(j);
        hyp_taken[j] = 1;
      }
    }
  }
  std::vector<int> gi, hj;
  for (size_t i = 0; i < gt.size(); ++i)
    if (gt_to_hyp[i] < 0) gi.push_back(static_cast<int>(i));
  for (size_t j = 0; j < hyp.size(); ++j)
    if (!hyp_taken[j]) hj.push_back(static_cast<int>(j));
  constexpr double kForbidden = 1e9;
  Eigen::MatrixXd cost = Eigen::MatrixXd::Constant(gi.size(), hj.size(), kForbidden);
  for (size_t a = 0; a < gi.size(); ++a)
    for (size_t b = 0; b < hj.size(); ++b) {
      const double d2 = (gt[gi[a]].pos - hyp[hj[b]].pos).squaredNorm();
      if (d2 <= thr2) cost(a, b) = d2;
    }
  const auto assign = solve_assignment(cost, kForbidden);
  for (size_t a = 0; a < gi.size(); ++a)
    if (assign[a] >= 0) {
      gt_to_hyp[gi[a]] = hj[assign[a]];
      hyp_taken[hj[assign[a]]] = 1;
    }

  for (size_t i = 0; i < gt.size(); ++i) {
    const int j = gt_to_hyp[i];
    if (j < 0) {
      ++fn_;
      continue;
    }
    ++tp_;
    ++gt_matched_[gt[i].id];
    dist_sum_ += (gt[i].pos - hyp[j].pos).norm();
    auto it = last_match_.find(gt[i].id);
    if (it != last_match_.end() && it->second != hyp[j].id) ++idsw_;
    last_match_[gt[i].id] = hyp[j].id;
  }
  for (size_t j = 0; j < hyp.size(); ++j)
    if (!hyp_taken[j]) ++fp_;
}

MotSummary MotAccumulator::summary() const {
  MotSummary s;
  s.frames = frames_;
  s.gt = gt_;
  s.hyp = hyp_;
  s.tp = tp_;
  s.fp = fp_;
  s.fn = fn_;
  s.id_switches = idsw_;
  s.motp = tp_ > 0 ? dist_sum_ / tp_ : 0.0;
  s.mota = gt_ > 0 ? 1.0 - static_cast<double>(fn_ + fp_ + idsw_) / gt_ : 0.0;

  // IDF1: one-to-one gt-id <-> hyp-id assignment maximizing co-located frames.
  std::vector<int> gids, hids;
  for (const auto& kv : gt_len_) gids.push_back(kv.first);
  for (const auto& kv : hyp_len_) hids.push_back(kv.first);
  std::map<int, int> gidx, hidx;
  for (size_t i = 0; i < gids.size(); ++i) gidx[gids[i]] = static_cast<int>(i);
  for (size_t j = 0; j < hids.size(); ++j) hidx[hids[j]] = static_cast<int>(j);
  Eigen::MatrixXd cost = Eigen::MatrixXd::Zero(gids.size(), hids.size());
  for (const auto& kv : pair_counts_)
    cost(gidx.at(kv.first.first), hidx.at(kv.first.second)) = -kv.second;
  const auto assign = solve_assignment(cost, 1e9);
  double idtp = 0;
  for (size_t i = 0; i < gids.size(); ++i)
    if (assign[i] >= 0) idtp += -cost(i, assign[i]);
  s.idp = hyp_ > 0 ? idtp / hyp_ : 0.0;
  s.idr = gt_ > 0 ? idtp / gt_ : 0.0;
  s.idf1 = (gt_ + hyp_) > 0 ? 2.0 * idtp / (gt_ + hyp_) : 0.0;

  s.gt_tracks = static_cast<int>(gt_len_.size());
  for (const auto& kv : gt_len_) {
    auto it = gt_matched_.find(kv.first);
    const double ratio = it == gt_matched_.end() ? 0.0 : static_cast<double>(it->second) / kv.second;
    if (ratio >= 0.8) ++s.mostly_tracked;
    if (ratio < 0.2) ++s.mostly_lost;
  }
  return s;
}

}  // namespace rt3d
