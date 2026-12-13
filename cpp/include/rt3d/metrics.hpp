// CLEAR-MOT (MOTA, MOTP, ID switches) and IDF1 for BEV point tracks, matched by Euclidean
// distance in the world frame. Used on simulated scenes where ground truth is exact; KITTI
// numbers will come from TrackEval (HOTA) once the dataset is available.
#pragma once

#include <Eigen/Dense>
#include <map>
#include <vector>

namespace rt3d {

struct IdPoint {
  int id;
  Eigen::Vector2d pos;
};

struct MotSummary {
  int frames = 0;
  int gt = 0;           // ground-truth object instances (summed over frames)
  int hyp = 0;          // hypothesis instances
  int tp = 0, fp = 0, fn = 0, id_switches = 0;
  double motp = 0.0;    // mean distance of matched pairs [m]
  double mota = 0.0;
  double idf1 = 0.0, idp = 0.0, idr = 0.0;
  int mostly_tracked = 0, mostly_lost = 0, gt_tracks = 0;
};

class MotAccumulator {
 public:
  explicit MotAccumulator(double match_threshold) : thr_(match_threshold) {}
  void add_frame(const std::vector<IdPoint>& gt, const std::vector<IdPoint>& hyp);
  MotSummary summary() const;

 private:
  double thr_;
  int frames_ = 0, gt_ = 0, hyp_ = 0, tp_ = 0, fp_ = 0, fn_ = 0, idsw_ = 0;
  double dist_sum_ = 0.0;
  std::map<int, int> last_match_;                  // gt id -> hyp id (most recent match)
  std::map<std::pair<int, int>, int> pair_counts_;  // (gt id, hyp id) -> frames within thr
  std::map<int, int> gt_len_, hyp_len_, gt_matched_;
};

}  // namespace rt3d
