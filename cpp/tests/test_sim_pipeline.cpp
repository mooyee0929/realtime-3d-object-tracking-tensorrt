#include <catch2/catch_test_macros.hpp>

#include "rt3d/sim.hpp"

using namespace rt3d;

TEST_CASE("sim: ground truth boxes are consistent with lifting") {
  SimConfig cfg;
  cfg.pixel_std = 0.0;
  cfg.p_miss = 0.0;
  cfg.fp_rate = 0.0;
  cfg.frames = 30;
  const auto frames = simulate_sequence(cfg);
  int checked = 0;
  for (const auto& fr : frames) {
    REQUIRE(fr.gt_world.size() == fr.gt_cls.size());
    for (const auto& b : fr.boxes) {
      REQUIRE(b.gt_id >= 0);
      REQUIRE(b.x1 <= b.x2);
      REQUIRE(b.y1 <= b.y2);
      const auto l = lift_box(cfg.camera, b.x1, b.y1, b.x2, b.y2, 1.0, 0.0, 200.0);
      if (!l) continue;
      for (const auto& g : fr.gt_world)
        if (g.id == b.gt_id) {
          // Near face of a <= 4.8 m x 1.9 m box: within ~3 m of the centre without noise
          // (boxes clipped at the image border can be a bit worse).
          const double err = (fr.world_from_ego.apply_inverse(g.pos) - l->ground).norm();
          if (b.x1 > 1 && b.x2 < cfg.camera.width - 2) REQUIRE(err < 3.0);
          ++checked;
        }
    }
  }
  REQUIRE(checked > 100);
}

TEST_CASE("sim: end-to-end tracking quality and ablations") {
  SimConfig cfg;
  cfg.frames = 150;
  cfg.seed = 11;
  const auto frames = simulate_sequence(cfg);
  TrackerParams cv;
  TrackerParams ctrv;
  ctrv.model = MotionModel::CTRV;
  TrackerParams no_comp;
  no_comp.ego_compensation = false;
  const LiftParams lp;
  const auto r_cv = evaluate_tracking(frames, cfg, cv, lp);
  const auto r_ctrv = evaluate_tracking(frames, cfg, ctrv, lp);
  const auto r_nc = evaluate_tracking(frames, cfg, no_comp, lp);
  INFO("MOTA cv " << r_cv.mot.mota << " ctrv " << r_ctrv.mot.mota << " no-comp " << r_nc.mot.mota);
  INFO("IDF1 cv " << r_cv.mot.idf1 << " ctrv " << r_ctrv.mot.idf1 << " no-comp " << r_nc.mot.idf1);
  REQUIRE(r_cv.mot.gt > 1000);
  // Floors measured on this seed with margin (the scene is dense: many objects are more than
  // half occluded, and monocular depth at 40-60 m is noisy). Mainly guards against regressions.
  REQUIRE(r_cv.mot.mota > 0.25);
  REQUIRE(r_ctrv.mot.mota > 0.15);
  // Ego-motion compensation: fewer identity switches, better IDF1.
  REQUIRE(r_cv.mot.id_switches < r_nc.mot.id_switches);
  REQUIRE(r_cv.mot.idf1 > r_nc.mot.idf1);
  // Lifting error grows with range.
  REQUIRE(r_cv.detection_error[2].mean_abs > r_cv.detection_error[0].mean_abs);
}
