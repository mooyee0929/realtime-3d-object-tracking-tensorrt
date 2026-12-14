// lift_eval: how well does each 3-D lifting method place KITTI ground-truth boxes?
//
// For every labelled Car / Pedestrian / Cyclist box (2-D height >= 25 px, in front of the
// camera) in the given tracking sequences, lifts the ground-truth 2-D box with the camera
// methods (ground plane, height prior, both fused) and from the Velodyne points at 64 and
// reduced beam counts, plus late fusion (LiDAR when the box has enough points, else the
// height prior). Compares the BEV position with the label's 3-D location and writes JSON:
// coverage, median / p90 / mean error, along-ray bias, error spread along / across the ray,
// mean NEES of the reported covariance, and per-range-bin medians for cars.
//
//   lift_eval --kitti-root DIR --seqs 0001,0006 --out F.json [--beams 64,32,16]
//             [--stride 1] [--pixel-std 2] [--lidar-min-points 5]
//             [--lidar-offset-car 1.0] [--lidar-offset-ped 0.15]
//             [--lidar-std-car 0.5,0.3] [--lidar-std-ped 0.25,0.2]
//             [--lidar-cluster near|mode] [--lidar-offset-model fixed|extent]
//             [--lidar-variants near:fixed:1.0:0.15,mode:extent:0:0.1,...]
//
// --lidar-variants adds methods "lidar64_<cluster>_<offset model>" (64 beams, car / pedestrian
// offsets as given), so several LiDAR lifting designs are scored in one pass over the scans.
//
// --points-from-depth DIR replaces the Velodyne scan by a dense depth map (DIR/<seq>.u16 from
// `python -m rt3d.depth_maps`, stereo or monocular): every depth pixel becomes a point and the
// "lidar_64" / "fusion_64" / "lidar64_*" methods then score that camera-only point source with
// the same lifting code (pseudo-LiDAR). Beam reduction does not apply, so --beams is 64.
#include <Eigen/Dense>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "rt3d/depth_map.hpp"
#include "rt3d/kitti_io.hpp"
#include "rt3d/lidar.hpp"
#include "rt3d/lifting.hpp"

using namespace rt3d;
namespace fs = std::filesystem;

namespace {

std::vector<std::string> split(const std::string& s, char sep) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string t;
  while (std::getline(ss, t, sep))
    if (!t.empty()) out.push_back(t);
  return out;
}

struct Sample {
  double err, along, across, nees, range;
};

struct Acc {
  int n_gt = 0;
  std::vector<Sample> s;
};

double quantile(std::vector<double> v, double q) {
  if (v.empty()) return NAN;
  std::sort(v.begin(), v.end());
  const double pos = q * static_cast<double>(v.size() - 1);
  const size_t i = static_cast<size_t>(pos);
  const double f = pos - static_cast<double>(i);
  return i + 1 < v.size() ? v[i] * (1 - f) + v[i + 1] * f : v[i];
}

// Robust spread: 1.4826 * median absolute deviation.
double robust_std(const std::vector<double>& v) {
  if (v.empty()) return NAN;
  const double m = quantile(v, 0.5);
  std::vector<double> d(v.size());
  for (size_t i = 0; i < v.size(); ++i) d[i] = std::abs(v[i] - m);
  return 1.4826 * quantile(d, 0.5);
}

std::string num(double x) {
  if (!std::isfinite(x)) return "null";
  char b[32];
  std::snprintf(b, sizeof(b), "%.4f", x);
  return b;
}

std::string acc_json(const Acc& a) {
  std::vector<double> err, along, across, nees;
  for (const auto& s : a.s) {
    err.push_back(s.err);
    along.push_back(s.along);
    across.push_back(s.across);
    nees.push_back(s.nees);
  }
  double mean = 0, mnees = 0;
  for (double e : err) mean += e;
  for (double e : nees) mnees += e;
  const double n = static_cast<double>(err.size());
  std::ostringstream o;
  o << "{\"n_gt\": " << a.n_gt << ", \"n_lifted\": " << a.s.size()
    << ", \"coverage\": " << num(a.n_gt ? n / a.n_gt : NAN)
    << ", \"median_err_m\": " << num(quantile(err, 0.5))
    << ", \"p90_err_m\": " << num(quantile(err, 0.9))
    << ", \"mean_err_m\": " << num(n ? mean / n : NAN)
    << ", \"along_bias_m\": " << num(quantile(along, 0.5))
    << ", \"along_std_m\": " << num(robust_std(along))
    << ", \"across_std_m\": " << num(robust_std(across))
    << ", \"mean_nees\": " << num(n ? mnees / n : NAN) << "}";
  return o.str();
}

}  // namespace

int main(int argc, char** argv) {
  std::string root, seqs_arg, out;
  std::string beams_arg = "64,32,16";
  int stride = 1;
  double pixel_std = 2.0;
  LidarLiftParams llp;
  std::string variants_arg, depth_dir;
  for (int i = 1; i < argc; ++i) {
    const std::string k = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error("missing value for " + k);
      return argv[++i];
    };
    if (k == "--kitti-root") root = next();
    else if (k == "--seqs") seqs_arg = next();
    else if (k == "--out") out = next();
    else if (k == "--beams") beams_arg = next();
    else if (k == "--lidar-variants") variants_arg = next();
    else if (k == "--points-from-depth") depth_dir = next();
    else if (k == "--stride") stride = std::max(1, std::stoi(next()));
    else if (k == "--pixel-std") pixel_std = std::stod(next());
    else if (parse_lidar_flag(k, next, llp)) continue;
    else {
      std::cerr << "unknown argument " << k << "\n";
      return 2;
    }
  }
  if (root.empty() || seqs_arg.empty() || out.empty()) {
    std::cerr << "usage: lift_eval --kitti-root DIR --seqs 0001,0006 --out F.json [options]\n";
    return 2;
  }
  if (fs::exists(fs::path(root) / "training")) root = (fs::path(root) / "training").string();
  std::vector<int> beams;
  for (const auto& b : split(beams_arg, ',')) beams.push_back(std::stoi(b));
  if (!depth_dir.empty()) beams = {64};

  static const char* kCls[] = {"car", "pedestrian", "cyclist"};
  // method -> class -> accumulator; method "<m>_car_range" bins for cars.
  std::map<std::string, std::map<std::string, Acc>> acc;
  std::vector<std::pair<std::string, LidarLiftParams>> variants;
  for (const auto& v : split(variants_arg, ',')) {
    const auto f = split(v, ':');
    if (f.size() != 4 || (f[0] != "near" && f[0] != "mode") || (f[1] != "fixed" && f[1] != "extent")) {
      std::cerr << "bad --lidar-variants entry " << v << " (cluster:offset_model:car:ped)\n";
      return 2;
    }
    LidarLiftParams p = llp;
    p.cluster = f[0] == "mode" ? LidarCluster::Mode : LidarCluster::Near;
    p.offset_model = f[1] == "extent" ? LidarOffset::Extent : LidarOffset::Fixed;
    p.center_offset_car = std::stod(f[2]);
    p.center_offset_ped = std::stod(f[3]);
    variants.emplace_back("lidar64_" + f[0] + "_" + f[1], p);
  }
  std::vector<std::string> methods = {"camera_ground", "camera_height_prior", "camera_fused"};
  for (int b : beams) {
    methods.push_back("lidar_" + std::to_string(b));
    methods.push_back("fusion_" + std::to_string(b));
  }
  for (const auto& v : variants) methods.push_back(v.first);
  if (!variants.empty() && std::find(beams.begin(), beams.end(), 64) == beams.end()) {
    std::cerr << "--lidar-variants needs 64 in --beams\n";
    return 2;
  }
  const double bins[] = {0, 20, 40, 80};
  auto bin_name = [&](double r) -> std::string {
    for (int i = 0; i < 3; ++i)
      if (r < bins[i + 1])
        return std::to_string(static_cast<int>(bins[i])) + "-" +
               std::to_string(static_cast<int>(bins[i + 1])) + "m";
    return "80m+";
  };
  std::map<int, std::vector<double>> car_points;  // beams -> in-box point counts for cars
  double proj_ms = 0;
  int n_scans = 0, n_missing = 0, n_missing_boxes = 0;

  try {
    for (const auto& seq : split(seqs_arg, ',')) {
      const std::string calib = root + "/calib/" + seq + ".txt";
      PinholeCamera cam = read_kitti_calib(calib);
      const LidarCalib lc = read_lidar_calib(calib);
      std::optional<DepthSequence> depth;
      if (!depth_dir.empty()) depth.emplace(depth_dir + "/" + seq + ".u16");
      std::map<int, std::vector<KittiBox>> by_frame;
      for (const auto& b : read_kitti_boxes(root + "/label_02/" + seq + ".txt"))
        if (b.cls >= 0 && b.z3 > 0.5 && b.y2 - b.y1 >= 25.0f) by_frame[b.frame].push_back(b);
      for (const auto& [fr, boxes] : by_frame) {
        if (fr % stride) continue;
        char name[32];
        std::snprintf(name, sizeof(name), "%06d.bin", fr);
        const fs::path bin = fs::path(root) / "velodyne" / seq / name;
        // A missing scan (KITTI 0001 frames 177-180) is not skipped: the camera methods are still
        // scored, LiDAR has no estimate there and fusion falls back to the camera.
        const bool have_scan = depth ? fr < depth->frames() : fs::exists(bin);
        const auto scan = have_scan && !depth ? read_velodyne_bin(bin.string())
                                              : std::vector<Eigen::Vector4f>{};
        std::map<int, std::vector<ImagePoint>> proj;
        if (!have_scan) {
          ++n_missing;
          n_missing_boxes += static_cast<int>(boxes.size());
        }
        for (int b : beams) {
          if (!have_scan) {
            proj[b] = {};
            continue;
          }
          const auto t0 = std::chrono::steady_clock::now();
          proj[b] = depth ? depth->points(fr, lc) : project_scan(scan, lc, cam.width, cam.height, b);
          if (b == 64)
            proj_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                           .count();
        }
        if (have_scan) ++n_scans;
        for (const auto& g : boxes) {
          const std::string cls = kCls[g.cls];
          const Eigen::Vector2d gt =
              camera_to_ego(cam, Eigen::Vector3d(g.x3, g.y3, g.z3)).head<2>();
          const Eigen::Vector2d dir = gt.normalized();
          const Eigen::Vector2d perp(-dir.y(), dir.x());
          const double range = gt.norm();
          auto add = [&](const std::string& m, const std::optional<LiftedPoint>& est) {
            for (const std::string& key : {cls, std::string("all")}) {
              Acc& a = acc[m][key];
              ++a.n_gt;
              if (!est) continue;
              const Eigen::Vector2d d = est->ground - gt;
              const double nees = d.dot(est->cov.ldlt().solve(d));
              a.s.push_back({d.norm(), d.dot(dir), d.dot(perp), nees, range});
            }
            if (g.cls == 0) {
              Acc& a = acc[m]["car_" + bin_name(range)];
              ++a.n_gt;
              if (est) {
                const Eigen::Vector2d d = est->ground - gt;
                a.s.push_back({d.norm(), d.dot(dir), d.dot(perp), 0, range});
              }
            }
          };
          LiftParams lp;
          lp.method = LiftMethod::GroundPlane;
          add("camera_ground", lift_box_with(cam, g.x1, g.y1, g.x2, g.y2, g.cls, pixel_std, lp));
          lp.method = LiftMethod::HeightPrior;
          const auto hp = lift_box_with(cam, g.x1, g.y1, g.x2, g.y2, g.cls, pixel_std, lp);
          add("camera_height_prior", hp);
          lp.method = LiftMethod::Fused;
          add("camera_fused", lift_box_with(cam, g.x1, g.y1, g.x2, g.y2, g.cls, pixel_std, lp));
          for (int b : beams) {
            const LidarLift l = lift_box_lidar(cam, proj[b], g.x1, g.y1, g.x2, g.y2, g.cls, llp);
            if (g.cls == 0) car_points[b].push_back(l.n_in_box);
            add("lidar_" + std::to_string(b), l.lifted);
            add("fusion_" + std::to_string(b), late_fusion(l.lifted, hp, llp));
          }
          for (const auto& [name, p] : variants)
            add(name, lift_box_lidar(cam, proj[64], g.x1, g.y1, g.x2, g.y2, g.cls, p).lifted);
        }
      }
    }
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
  if (n_scans == 0) {
    std::cerr << "no Velodyne scans / depth frames found\n";
    return 1;
  }

  std::ofstream f(out);
  f << "{\n  \"seqs\": \"" << seqs_arg << "\", \"stride\": " << stride
    << ", \"point_source\": \"" << (depth_dir.empty() ? std::string("velodyne") : depth_dir) << "\""
    << ", \"scans\": " << n_scans << ", \"missing_scans\": " << n_missing
    << ", \"boxes_in_missing_scans\": " << n_missing_boxes
    << ", \"min_points\": " << llp.min_points << ", \"pixel_std\": " << pixel_std
    << ",\n  \"lidar_cluster\": \"" << (llp.cluster == LidarCluster::Mode ? "mode" : "near")
    << "\", \"lidar_offset_model\": \""
    << (llp.offset_model == LidarOffset::Extent ? "extent" : "fixed") << "\""
    << ",\n  \"lidar_center_offset\": {\"car\": " << llp.center_offset_car
    << ", \"pedestrian\": " << llp.center_offset_ped << "}"
    << ",\n  \"lidar_std_along_across\": {\"car\": [" << llp.std_along_car << ", "
    << llp.std_across_car << "], \"pedestrian\": [" << llp.std_along_ped << ", "
    << llp.std_across_ped << "]}"
    << ",\n  \"projection_ms_64\": " << num(proj_ms / n_scans) << ",\n  \"car_points_in_box_median\": {";
  bool first = true;
  for (const auto& [b, v] : car_points) {
    std::vector<double> d(v.begin(), v.end());
    f << (first ? "" : ", ") << "\"" << b << "\": " << num(quantile(d, 0.5));
    first = false;
  }
  f << "},\n  \"methods\": {\n";
  for (size_t mi = 0; mi < methods.size(); ++mi) {
    f << "    \"" << methods[mi] << "\": {";
    bool fk = true;
    for (const auto& [key, a] : acc[methods[mi]]) {
      f << (fk ? "" : ",") << "\n      \"" << key << "\": " << acc_json(a);
      fk = false;
    }
    f << "\n    }" << (mi + 1 < methods.size() ? "," : "") << "\n";
  }
  f << "  }\n}\n";
  std::cerr << "scans " << n_scans << " (missing " << n_missing << "), projection "
            << proj_ms / n_scans << " ms/scan, " << n_missing_boxes << " boxes in frames without a scan -> " << out << "\n";
  return 0;
}
