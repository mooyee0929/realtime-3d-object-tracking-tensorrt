// Offline tracking from a KITTI-format box file (detector output cached by `track --dets-out`,
// or ground-truth labels as oracle detections). No images or network needed, so tracker
// variants can be compared quickly on real KITTI geometry and ego motion.
//
//   track_dets --dets dets/0001.txt --calib calib/0001.txt --oxts oxts/0001.txt \
//       --out results/0001.txt [--motion cv|ctrv] [--no-ego-comp] [--euclidean-gate]
//       [--lift ground|height|fused] [--min-hits 2] [--score-thr 0.4] [--pixel-std 2]
//       [--oracle-noise PX] [--oracle-drop P] [--seed S]
//       [--lidar-dir velodyne/0001 [--lidar-mode fusion|only] [--lidar-beams 64]
//        [--lidar-min-points 5] [--lidar-offset-car M] [--lidar-offset-ped M]
//        [--lidar-std-car ALONG,ACROSS] [--lidar-std-ped ALONG,ACROSS]]
//
// With --lidar-dir, each frame's Velodyne scan is projected into the image. "fusion" (late
// camera-LiDAR fusion) uses the LiDAR position and its measurement noise when the box has at
// least --lidar-min-points clustered points and the camera lift (--lift) otherwise; "only"
// drops boxes without enough points (LiDAR-depth upper bound). --lidar-beams 32/16 emulates
// sparser sensors by keeping every 2nd/4th approximate laser ring.
//
// --depth-file DIR/<seq>.u16 (from `python -m rt3d.depth_maps`) uses a dense stereo or
// monocular depth map as the point source instead of --lidar-dir (camera-only pseudo-LiDAR);
// every --lidar-* option then applies to those points.
//
// Association options: --low-score-thr S keeps boxes with S <= score < --score-thr as
// low-confidence detections (ByteTrack second stage: they can only extend confirmed tracks);
// --iou-weight W adds W * (1 - IoU) of the image boxes to the cost, --iou-gate G forbids pairs
// with IoU < G. Filter tuning: --accel-std A, --min-extra-cov C, --gate-chi2 X, --max-misses N.
//
// Pilot (DispCov): --dump-meas F writes one line per input box (in file order within each frame)
// with the camera lift, the depth lift and its disparity statistics, which one was used, and
// the label's BEV position when the box file is a label file. --meas-file F replaces the
// position and covariance of each used box by the line with the same (frame, index):
//   frame index valid px py cxx cxy cyy      (valid 0 = keep the built-in measurement).
//
// --meas-model F (with --depth-file or --lidar-dir): calibrated range-model covariances for the
// depth and height-prior estimates, fused as a product of Gaussians when late fusion accepts the
// depth estimate (rt3d/meas_model.hpp; parameters from scripts/fit_meas_model.py). Ported from
// the DispCov pilot's "F2cal" variant (branch pilot/dispcov, PILOT.md).
//
// Output: KITTI tracking rows (TrackEval Kitti2DBox format) for confirmed tracks that were
// updated by a detection in that frame, using that detection's 2-D box.
#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <optional>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "rt3d/depth_map.hpp"
#include "rt3d/meas_model.hpp"
#include "rt3d/kitti_io.hpp"
#include "rt3d/lidar.hpp"
#include "rt3d/lifting.hpp"
#include "rt3d/tracker.hpp"

using namespace rt3d;

int main(int argc, char** argv) {
  std::string dets_path, calib, oxts, out;
  std::string motion = "cv", lift = "ground";
  bool ego_comp = true, euclid = false;
  int min_hits = -1, max_misses = -1;
  double score_thr = 0.4, pixel_std = 2.0, oracle_noise = 0.0, oracle_drop = 0.0;
  double cam_height = 1.65, gate = -1, low_thr = -1, iou_weight = 0, iou_gate = 0;
  double accel_std = -1, extra_cov = -1;
  unsigned seed = 0;
  std::string lidar_dir, lidar_mode = "fusion", depth_file, dump_meas, meas_file, meas_model_file;
  int lidar_beams = 64;
  LidarLiftParams llp;
  for (int i = 1; i < argc; ++i) {
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + argv[i]);
      return argv[++i];
    };
    const std::string k = argv[i];
    if (k == "--dets") dets_path = next();
    else if (k == "--calib") calib = next();
    else if (k == "--oxts") oxts = next();
    else if (k == "--out") out = next();
    else if (k == "--motion") motion = next();
    else if (k == "--lift") lift = next();
    else if (k == "--no-ego-comp") ego_comp = false;
    else if (k == "--euclidean-gate") euclid = true;
    else if (k == "--min-hits") min_hits = std::stoi(next());
    else if (k == "--max-misses") max_misses = std::stoi(next());
    else if (k == "--gate-chi2") gate = std::stod(next());
    else if (k == "--score-thr") score_thr = std::stod(next());
    else if (k == "--low-score-thr") low_thr = std::stod(next());
    else if (k == "--iou-weight") iou_weight = std::stod(next());
    else if (k == "--iou-gate") iou_gate = std::stod(next());
    else if (k == "--accel-std") accel_std = std::stod(next());
    else if (k == "--min-extra-cov") extra_cov = std::stod(next());
    else if (k == "--pixel-std") pixel_std = std::stod(next());
    else if (k == "--cam-height") cam_height = std::stod(next());
    else if (k == "--oracle-noise") oracle_noise = std::stod(next());
    else if (k == "--oracle-drop") oracle_drop = std::stod(next());
    else if (k == "--seed") seed = static_cast<unsigned>(std::stoul(next()));
    else if (k == "--lidar-dir") lidar_dir = next();
    else if (k == "--depth-file") depth_file = next();
    else if (k == "--lidar-mode") lidar_mode = next();
    else if (k == "--lidar-beams") lidar_beams = std::stoi(next());
    else if (k == "--dump-meas") dump_meas = next();
    else if (k == "--meas-file") meas_file = next();
    else if (k == "--meas-model") meas_model_file = next();
    else if (parse_lidar_flag(k, next, llp)) continue;
    else {
      std::cerr << "unknown argument " << k << "\n";
      return 2;
    }
  }
  if (dets_path.empty() || calib.empty() || out.empty()) {
    std::cerr << "usage: track_dets --dets F --calib F [--oxts F] --out F [options]\n";
    return 2;
  }
  try {
    PinholeCamera cam = read_kitti_calib(calib);
    cam.height_above_ground = cam_height;
    const std::vector<Pose2> poses = oxts.empty() ? std::vector<Pose2>{} : read_oxts_poses(oxts);
    const auto boxes = read_kitti_boxes(dets_path);
    int n_frames = static_cast<int>(poses.size());
    std::map<int, std::vector<KittiBox>> by_frame;
    for (const auto& b : boxes) {
      by_frame[b.frame].push_back(b);
      n_frames = std::max(n_frames, b.frame + 1);
    }

    TrackerParams tp;
    tp.model = motion == "ctrv" ? MotionModel::CTRV : MotionModel::ConstantVelocity;
    tp.ego_compensation = ego_comp;
    tp.mahalanobis_gating = !euclid;
    if (min_hits > 0) tp.min_hits = min_hits;
    if (max_misses >= 0) tp.max_misses = max_misses;
    if (gate > 0) tp.gate_chi2 = gate;
    if (accel_std > 0) tp.noise.accel_std = accel_std;
    if (extra_cov >= 0) tp.min_extra_cov = extra_cov;
    tp.iou_weight = iou_weight;
    tp.iou_gate = iou_gate;
    LiftParams lp;
    lp.method = lift == "height" ? LiftMethod::HeightPrior
                : lift == "fused" ? LiftMethod::Fused
                                  : LiftMethod::GroundPlane;
    if (lidar_mode != "fusion" && lidar_mode != "only")
      throw std::runtime_error("--lidar-mode must be fusion or only");
    if (!lidar_dir.empty() && !depth_file.empty())
      throw std::runtime_error("--lidar-dir and --depth-file are exclusive");
    const bool use_lidar = !lidar_dir.empty() || !depth_file.empty();
    LidarCalib lcal;
    if (use_lidar) lcal = read_lidar_calib(calib);
    std::optional<DepthSequence> depth;
    if (!depth_file.empty()) depth.emplace(depth_file);
    long n_lidar = 0, n_camera = 0, n_scans_missing = 0;
    double lidar_ms = 0;
    MultiObjectTracker tracker(tp);
    std::mt19937 rng(seed);
    std::normal_distribution<double> noise(0.0, oracle_noise > 0 ? oracle_noise : 1.0);
    std::bernoulli_distribution drop(oracle_drop);

    struct Meas {
      bool valid = false;
      Eigen::Vector2d pos = Eigen::Vector2d::Zero();
      Eigen::Matrix2d cov = Eigen::Matrix2d::Identity();
    };
    std::map<int, std::vector<Meas>> meas;
    if (!meas_file.empty()) {
      std::ifstream mf(meas_file);
      if (!mf) throw std::runtime_error("cannot open " + meas_file);
      int fr, idx, valid;
      double px, py, cxx, cxy, cyy;
      while (mf >> fr >> idx >> valid >> px >> py >> cxx >> cxy >> cyy) {
        auto& v = meas[fr];
        if (static_cast<int>(v.size()) <= idx) v.resize(idx + 1);
        v[idx].valid = valid != 0;
        v[idx].pos = Eigen::Vector2d(px, py);
        v[idx].cov << cxx, cxy, cxy, cyy;
      }
    }
    std::optional<MeasModel> meas_model;
    if (!meas_model_file.empty()) {
      if (!use_lidar) throw std::runtime_error("--meas-model needs --depth-file or --lidar-dir");
      meas_model = load_meas_model(meas_model_file);
    }
    std::ofstream dump;
    if (!dump_meas.empty()) {
      dump.open(dump_meas);
      dump << "# frame idx cls score status x1 y1 x2 y2 cam_ok cam_x cam_y cam_cxx cam_cxy cam_cyy"
              " st_ok st_x st_y n_valid_box n_cluster n_grid inv_z_med inv_z_mad used_stereo"
              " gt_ok gt_x gt_y track_id occluded\n";
      dump.precision(6);
    }

    std::ofstream f(out);
    double step_us = 0;
    for (int fr = 0; fr < n_frames; ++fr) {
      std::vector<Detection> dets;
      std::vector<KittiBox> used;
      std::vector<ImagePoint> pts;
      bool have_scan = false;
      if (depth) {
        const auto t0 = std::chrono::steady_clock::now();
        pts = depth->points(fr, lcal);
        lidar_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                        .count();
        have_scan = fr < depth->frames();
        if (!have_scan) ++n_scans_missing;
      } else if (use_lidar) {
        char name[32];
        std::snprintf(name, sizeof(name), "/%06d.bin", fr);
        std::ifstream probe(lidar_dir + name);
        if (probe) {
          const auto t0 = std::chrono::steady_clock::now();
          pts = project_scan(read_velodyne_bin(lidar_dir + name), lcal, cam.width, cam.height,
                             lidar_beams);
          lidar_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                          .count();
          have_scan = true;
        } else {
          ++n_scans_missing;
        }
      }
      int box_idx = -1;
      for (KittiBox b : by_frame[fr]) {
        ++box_idx;
        const bool low = b.score < score_thr;
        auto dump_skip = [&](int status) {
          if (dump.is_open())
            dump << fr << " " << box_idx << " " << b.cls << " " << b.score << " " << status
                 << " 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 " << b.track_id << " "
                 << b.occluded << "\n";
        };
        if (b.cls < 0 || (low && (low_thr < 0 || b.score < low_thr))) {
          dump_skip(-1);
          continue;
        }
        if (oracle_drop > 0 && drop(rng)) {
          dump_skip(-2);
          continue;
        }
        if (oracle_noise > 0) {
          b.x1 += static_cast<float>(noise(rng));
          b.y1 += static_cast<float>(noise(rng));
          b.x2 += static_cast<float>(noise(rng));
          b.y2 += static_cast<float>(noise(rng));
        }
        std::optional<LiftedPoint> lidar;
        LidarLift ll;
        if (have_scan) {
          ll = lift_box_lidar(cam, pts, b.x1, b.y1, b.x2, b.y2, b.cls, llp);
          lidar = ll.lifted;
        }
        std::optional<LiftedPoint> l, camera;
        bool used_st = false;
        if (use_lidar && lidar_mode == "only") {
          if (lidar) {
            l = lidar;
            used_st = true;
            ++n_lidar;
          }
        } else {
          camera = lift_box_with(cam, b.x1, b.y1, b.x2, b.y2, b.cls, pixel_std, lp);
          l = late_fusion(lidar, camera, llp, &used_st);
          if (used_st) ++n_lidar;
          else if (l) ++n_camera;
        }
        if (dump.is_open()) {
          int n_grid = 0;
          if (depth) {
            const double sw = llp.shrink * (b.x2 - b.x1), sh = llp.shrink * (b.y2 - b.y1);
            const int st = depth->step();
            const int gx0 = static_cast<int>(std::ceil((b.x1 + sw) / st));
            const int gx1 = static_cast<int>(std::floor((b.x2 - sw) / st));
            const int gy0 = static_cast<int>(std::ceil((b.y1 + sh) / st));
            const int gy1 = static_cast<int>(std::floor((b.y2 - sh) / st));
            const int gw = (depth->width() + st - 1) / st, gh = (depth->height() + st - 1) / st;
            const int nx = std::min(gx1, gw - 1) - std::max(gx0, 0) + 1;
            const int ny = std::min(gy1, gh - 1) - std::max(gy0, 0) + 1;
            n_grid = std::max(0, nx) * std::max(0, ny);
          }
          const bool gt_ok = b.z3 > 0.5;
          Eigen::Vector2d gt = Eigen::Vector2d::Zero();
          if (gt_ok) gt = camera_to_ego(cam, Eigen::Vector3d(b.x3, b.y3, b.z3)).head<2>();
          dump << fr << " " << box_idx << " " << b.cls << " " << b.score << " " << (low ? 1 : 0)
               << " " << b.x1 << " " << b.y1 << " " << b.x2 << " " << b.y2 << " "
               << (camera ? 1 : 0) << " ";
          if (camera)
            dump << camera->ground.x() << " " << camera->ground.y() << " " << camera->cov(0, 0)
                 << " " << camera->cov(0, 1) << " " << camera->cov(1, 1) << " ";
          else
            dump << "0 0 0 0 0 ";
          dump << (lidar ? 1 : 0) << " ";
          if (lidar) dump << lidar->ground.x() << " " << lidar->ground.y() << " ";
          else dump << "0 0 ";
          dump << ll.n_valid_box << " " << ll.n_cluster << " " << n_grid << " " << ll.inv_z_med
               << " " << ll.inv_z_mad << " " << (used_st ? 1 : 0) << " " << (gt_ok ? 1 : 0) << " "
               << gt.x() << " " << gt.y() << " " << b.track_id << " " << b.occluded << "\n";
        }
        if (meas_model && !(use_lidar && lidar_mode == "only"))
          l = calibrated_measurement(lidar, used_st, camera, b.cls, *meas_model);
        if (!l) continue;  // above the horizon or beyond range
        if (!meas.empty()) {
          const auto it = meas.find(fr);
          if (it != meas.end() && box_idx < static_cast<int>(it->second.size()) &&
              it->second[box_idx].valid) {
            l->ground = it->second[box_idx].pos;
            l->cov = it->second[box_idx].cov;
          }
        }
        Detection d{l->ground, l->cov, b.cls, b.score};
        d.box = Eigen::Vector4d(b.x1, b.y1, b.x2, b.y2);
        d.low = low;
        dets.push_back(d);
        used.push_back(b);
      }
      // Without OXTS the ego is assumed static (identity pose).
      const Pose2 pose = fr < static_cast<int>(poses.size()) ? poses[fr] : Pose2{};
      const auto t0 = std::chrono::steady_clock::now();
      const auto tracks = tracker.step(dets, 0.1, pose);
      step_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0)
                     .count();
      for (const auto& t : tracks) {
        if (t.det_index < 0) continue;
        const KittiBox& b = used[t.det_index];
        const Eigen::Vector2d ego = ego_comp ? pose.apply_inverse(t.pos) : t.pos;
        f << format_kitti_track_row({fr, t.id, t.cls, b.x1, b.y1, b.x2, b.y2, b.score, ego}, cam)
          << "\n";
      }
    }
    std::cerr << "frames " << n_frames << ", mean tracker step " << step_us / std::max(1, n_frames)
              << " us\n";
    if (use_lidar)
      std::cerr << "lidar (" << lidar_mode << ", " << lidar_beams << " beams): " << n_lidar
                << " boxes from LiDAR, " << n_camera << " from camera, " << n_scans_missing
                << " scans missing, projection " << lidar_ms / std::max(1, n_frames)
                << " ms/frame\n";
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
