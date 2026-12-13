// Tracking ablations on simulated driving scenes with exact ground truth.
//   sim_eval --seeds 5 --frames 300 --out results/tracking_sim.json
// Variants: motion model (CV / CTRV) x gating (Mahalanobis / Euclidean) x ego compensation,
// plus the lifting centre offset and detector-noise sweeps.
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

#include "rt3d/sim.hpp"

using namespace rt3d;

namespace {

struct Variant {
  std::string name;
  std::function<void(SimConfig&, TrackerParams&, LiftParams&)> apply;
};

struct Agg {
  double mota = 0, motp = 0, idf1 = 0, idsw = 0, fp = 0, fn = 0, mt = 0, ml = 0, gt_tracks = 0,
         step_us = 0;
  std::vector<double> det_err = {0, 0, 0}, trk_err = {0, 0, 0};
  int n = 0;
  void add(const SimEvalResult& r) {
    mota += r.mot.mota;
    motp += r.mot.motp;
    idf1 += r.mot.idf1;
    idsw += r.mot.id_switches;
    fp += r.mot.fp;
    fn += r.mot.fn;
    mt += r.mot.mostly_tracked;
    ml += r.mot.mostly_lost;
    gt_tracks += r.mot.gt_tracks;
    step_us += r.mean_step_us;
    for (int b = 0; b < 3; ++b) {
      det_err[b] += r.detection_error[b].mean_abs;
      trk_err[b] += r.track_error[b].mean_abs;
    }
    ++n;
  }
};

std::string fmt(double v) {
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.4f", v);
  return buf;
}

}  // namespace

int main(int argc, char** argv) {
  int seeds = 5, frames = 300;
  std::string out = "results/tracking_sim.json";
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--seeds") && i + 1 < argc) seeds = std::stoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--frames") && i + 1 < argc) frames = std::stoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
  }

  const std::vector<Variant> variants = {
      {"cv", [](SimConfig&, TrackerParams&, LiftParams&) {}},
      {"ctrv", [](SimConfig&, TrackerParams& t, LiftParams&) { t.model = MotionModel::CTRV; }},
      {"ctrv_no_lateral_noise",
       [](SimConfig&, TrackerParams& t, LiftParams&) {
         t.model = MotionModel::CTRV;
         t.noise.ctrv_pos_std = 0.0;
       }},
      {"cv_euclidean_gate",
       [](SimConfig&, TrackerParams& t, LiftParams&) { t.mahalanobis_gating = false; }},
      {"ctrv_euclidean_gate",
       [](SimConfig&, TrackerParams& t, LiftParams&) {
         t.model = MotionModel::CTRV;
         t.mahalanobis_gating = false;
       }},
      {"cv_no_ego_comp",
       [](SimConfig&, TrackerParams& t, LiftParams&) { t.ego_compensation = false; }},
      {"cv_no_center_offset",
       [](SimConfig&, TrackerParams&, LiftParams& l) {
         l.center_offset_car = 0;
         l.center_offset_ped = 0;
       }},
      {"cv_lift_height_prior",
       [](SimConfig&, TrackerParams&, LiftParams& l) { l.method = LiftMethod::HeightPrior; }},
      {"cv_lift_fused",
       [](SimConfig&, TrackerParams&, LiftParams& l) { l.method = LiftMethod::Fused; }},
      {"cv_lift_ground_pitch_err",
       [](SimConfig& s, TrackerParams&, LiftParams&) { s.camera_pitch_error = 0.01; }},
      {"cv_lift_height_prior_pitch_err",
       [](SimConfig& s, TrackerParams&, LiftParams& l) {
         s.camera_pitch_error = 0.01;
         l.method = LiftMethod::HeightPrior;
       }},
      {"cv_lift_fused_pitch_err",
       [](SimConfig& s, TrackerParams&, LiftParams& l) {
         s.camera_pitch_error = 0.01;
         l.method = LiftMethod::Fused;
       }},
      {"cv_min_hits_1", [](SimConfig&, TrackerParams& t, LiftParams&) { t.min_hits = 1; }},
      {"cv_min_hits_3", [](SimConfig&, TrackerParams& t, LiftParams&) { t.min_hits = 3; }},
      {"cv_no_coasting_output",
       [](SimConfig&, TrackerParams& t, LiftParams&) { t.output_coasting = 0; }},
      {"cv_clean_detections",
       [](SimConfig& s, TrackerParams&, LiftParams&) {
         s.pixel_std = 0;
         s.p_miss = 0;
         s.fp_rate = 0;
       }},
      {"cv_noise_px1", [](SimConfig& s, TrackerParams&, LiftParams&) { s.pixel_std = 1.0; }},
      {"cv_noise_px4", [](SimConfig& s, TrackerParams&, LiftParams&) { s.pixel_std = 4.0; }},
      {"ctrv_noise_px4",
       [](SimConfig& s, TrackerParams& t, LiftParams&) {
         s.pixel_std = 4.0;
         t.model = MotionModel::CTRV;
       }},
      {"cv_miss30",
       [](SimConfig& s, TrackerParams&, LiftParams&) { s.p_miss = 0.3; }},
  };

  std::ofstream js(out);
  if (!js) {
    std::cerr << "cannot write " << out << "\n";
    return 1;
  }
  SimConfig base;
  js << "{\n  \"benchmark\": \"tracking_sim\",\n  \"seeds\": " << seeds
     << ",\n  \"frames_per_seed\": " << frames << ",\n  \"dt\": " << base.dt
     << ",\n  \"match_threshold_m\": 2.0,\n  \"base_config\": {\"n_cars\": " << base.n_cars
     << ", \"n_pedestrians\": " << base.n_pedestrians << ", \"pixel_std\": " << base.pixel_std
     << ", \"p_miss\": " << base.p_miss << ", \"fp_rate\": " << base.fp_rate
     << ", \"occlusion_threshold\": " << base.occlusion_threshold
     << ", \"ego_speed\": " << base.ego_speed << ", \"max_range\": " << base.max_range
     << "},\n  \"range_buckets_m\": [[0, 20], [20, 40], [40, 60]],\n  \"variants\": [\n";
  for (size_t v = 0; v < variants.size(); ++v) {
    Agg agg;
    for (int s = 0; s < seeds; ++s) {
      SimConfig cfg;
      cfg.frames = frames;
      cfg.seed = 1000 + s;
      TrackerParams tp;
      LiftParams lp;
      variants[v].apply(cfg, tp, lp);
      const auto seq = simulate_sequence(cfg);
      agg.add(evaluate_tracking(seq, cfg, tp, lp));
    }
    const double n = agg.n;
    auto arr = [&](const std::vector<double>& a) {
      return "[" + fmt(a[0] / n) + ", " + fmt(a[1] / n) + ", " + fmt(a[2] / n) + "]";
    };
    js << "    {\"name\": \"" << variants[v].name << "\", \"mota\": " << fmt(agg.mota / n)
       << ", \"idf1\": " << fmt(agg.idf1 / n) << ", \"motp_m\": " << fmt(agg.motp / n)
       << ", \"id_switches\": " << fmt(agg.idsw / n) << ", \"fp\": " << fmt(agg.fp / n)
       << ", \"fn\": " << fmt(agg.fn / n) << ", \"mostly_tracked\": " << fmt(agg.mt / n)
       << ", \"mostly_lost\": " << fmt(agg.ml / n) << ", \"gt_tracks\": " << fmt(agg.gt_tracks / n)
       << ", \"tracker_step_us\": " << fmt(agg.step_us / n)
       << ", \"detection_error_m\": " << arr(agg.det_err)
       << ", \"track_error_m\": " << arr(agg.trk_err) << "}"
       << (v + 1 < variants.size() ? "," : "") << "\n";
    std::cout << variants[v].name << ": MOTA " << agg.mota / n << " IDF1 " << agg.idf1 / n
              << " IDSW " << agg.idsw / n << "\n";
  }
  js << "  ]\n}\n";
  return 0;
}
