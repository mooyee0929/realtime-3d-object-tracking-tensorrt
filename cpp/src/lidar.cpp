#include "rt3d/lidar.hpp"

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace rt3d {

Eigen::Vector3d LidarCalib::velo_to_rect(const Eigen::Vector3d& p_velo) const {
  return R_rect * (Tr_velo_cam.leftCols<3>() * p_velo + Tr_velo_cam.col(3));
}

LidarCalib read_lidar_calib(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open calib " + path);
  LidarCalib c;
  bool have_tr = false, have_p2 = false;
  std::string line;
  while (std::getline(f, line)) {
    std::istringstream ss(line);
    std::string key;
    ss >> key;
    if (!key.empty() && key.back() == ':') key.pop_back();
    auto read = [&](double* v, int n) {
      for (int i = 0; i < n; ++i)
        if (!(ss >> v[i])) throw std::runtime_error("malformed " + key + " in " + path);
    };
    double v[12];
    if (key == "R_rect" || key == "R0_rect") {
      read(v, 9);
      for (int r = 0; r < 3; ++r)
        for (int k = 0; k < 3; ++k) c.R_rect(r, k) = v[3 * r + k];
    } else if (key == "Tr_velo_cam" || key == "Tr_velo_to_cam") {
      read(v, 12);
      for (int r = 0; r < 3; ++r)
        for (int k = 0; k < 4; ++k) c.Tr_velo_cam(r, k) = v[4 * r + k];
      have_tr = true;
    } else if (key == "P2") {
      read(v, 12);
      for (int r = 0; r < 3; ++r)
        for (int k = 0; k < 4; ++k) c.P2(r, k) = v[4 * r + k];
      have_p2 = true;
    }
  }
  if (!have_tr || !have_p2) throw std::runtime_error("no Tr_velo_cam / P2 in " + path);
  return c;
}

std::vector<Eigen::Vector4f> read_velodyne_bin(const std::string& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) throw std::runtime_error("cannot open " + path);
  const std::streamsize bytes = f.tellg();
  f.seekg(0);
  std::vector<Eigen::Vector4f> pts(static_cast<size_t>(bytes) / sizeof(Eigen::Vector4f));
  f.read(reinterpret_cast<char*>(pts.data()),
         static_cast<std::streamsize>(pts.size() * sizeof(Eigen::Vector4f)));
  return pts;
}

int hdl64_ring(const Eigen::Vector3f& p) {
  const double elev = std::atan2(p.z(), std::hypot(p.x(), p.y())) * 180.0 / M_PI;
  constexpr double kTop = 2.0, kUpperPitch = 10.33 / 31.0, kLowerTop = -8.83, kLowerPitch = 0.5;
  if (elev > 0.5 * (-8.33 + kLowerTop)) {
    const int r = static_cast<int>(std::lround((kTop - elev) / kUpperPitch));
    return std::clamp(r, 0, 31);
  }
  const int r = 32 + static_cast<int>(std::lround((kLowerTop - elev) / kLowerPitch));
  return std::clamp(r, 32, 63);
}

bool keep_ring(int ring, int beams) {
  if (beams >= 64) return true;
  const int k = 64 / std::max(1, beams);
  return ring % k == 0;
}

std::vector<ImagePoint> project_scan(const std::vector<Eigen::Vector4f>& scan,
                                     const LidarCalib& calib, int width, int height, int beams,
                                     double min_depth) {
  std::vector<ImagePoint> out;
  out.reserve(scan.size() / 4);
  // Fold the rectification into the projection once: x_rect = A p + b.
  const Eigen::Matrix3d A = calib.R_rect * calib.Tr_velo_cam.leftCols<3>();
  const Eigen::Vector3d b = calib.R_rect * calib.Tr_velo_cam.col(3);
  const Eigen::Matrix3d P = calib.P2.leftCols<3>();
  const Eigen::Vector3d t = calib.P2.col(3);
  for (const auto& q : scan) {
    if (q.x() < 0.0f) continue;  // behind the sensor: cannot be in the forward camera
    const Eigen::Vector3d c = A * q.head<3>().cast<double>() + b;
    if (c.z() < min_depth) continue;
    const Eigen::Vector3d h = P * c + t;
    const double u = h.x() / h.z(), v = h.y() / h.z();
    if (u < 0 || v < 0 || u >= width || v >= height) continue;
    if (beams < 64 && !keep_ring(hdl64_ring(q.head<3>()), beams)) continue;
    out.push_back({c, u, v});
  }
  return out;
}

bool parse_lidar_flag(const std::string& flag, const std::function<std::string()>& next,
                      LidarLiftParams& lp) {
  auto pair = [&](double& a, double& b) {
    const std::string v = next();
    const size_t c = v.find(',');
    if (c == std::string::npos) throw std::runtime_error(flag + " expects ALONG,ACROSS");
    a = std::stod(v.substr(0, c));
    b = std::stod(v.substr(c + 1));
  };
  if (flag == "--lidar-min-points") lp.min_points = std::stoi(next());
  else if (flag == "--lidar-offset-car") lp.center_offset_car = std::stod(next());
  else if (flag == "--lidar-offset-ped") lp.center_offset_ped = std::stod(next());
  else if (flag == "--lidar-std-car") pair(lp.std_along_car, lp.std_across_car);
  else if (flag == "--lidar-std-ped") pair(lp.std_along_ped, lp.std_across_ped);
  else if (flag == "--lidar-std-scale") lp.std_scale = std::stod(next());
  else if (flag == "--lidar-check-rel") lp.check_rel = std::stod(next());
  else if (flag == "--lidar-check-abs") lp.check_abs = std::stod(next());
  else if (flag == "--lidar-cluster") {
    const std::string v = next();
    if (v != "near" && v != "mode") throw std::runtime_error("--lidar-cluster near|mode");
    lp.cluster = v == "mode" ? LidarCluster::Mode : LidarCluster::Near;
  } else if (flag == "--lidar-offset-model") {
    const std::string v = next();
    if (v != "fixed" && v != "extent") throw std::runtime_error("--lidar-offset-model fixed|extent");
    lp.offset_model = v == "extent" ? LidarOffset::Extent : LidarOffset::Fixed;
  }
  else return false;
  return true;
}

LidarLift lift_box_lidar(const PinholeCamera& cam, const std::vector<ImagePoint>& pts, double x1,
                         double y1, double x2, double y2, int cls, const LidarLiftParams& lp) {
  LidarLift res;
  const double sw = lp.shrink * (x2 - x1), sh = lp.shrink * (y2 - y1);
  const double u0 = x1 + sw, u1 = x2 - sw, v0 = y1 + sh, v1 = y2 - sh;
  std::vector<Eigen::Vector3d> ego;  // (x forward, y left, z up)
  std::vector<double> cam_z;
  for (const auto& p : pts) {
    if (p.u < u0 || p.u > u1 || p.v < v0 || p.v > v1) continue;
    ++res.n_valid_box;
    const Eigen::Vector3d e = camera_to_ego(cam, p.cam);
    if (e.z() < lp.ground_clearance) continue;
    ego.push_back(e);
    cam_z.push_back(p.cam.z());
  }
  res.n_in_box = static_cast<int>(ego.size());
  if (ego.empty()) return res;
  std::vector<double> range(ego.size());
  for (size_t i = 0; i < ego.size(); ++i) range[i] = ego[i].head<2>().norm();
  std::vector<double> sorted = range;
  std::sort(sorted.begin(), sorted.end());
  const bool car = cls == 0;
  double near;
  if (lp.cluster == LidarCluster::Mode) {
    // Start of the range window [r, r + w] holding the most points (nearest on ties).
    const double w = car ? lp.peak_window_car : lp.peak_window_ped;
    size_t best = 0, best_n = 0, j = 0;
    for (size_t i = 0; i < sorted.size(); ++i) {
      j = std::max(j, i);
      while (j < sorted.size() && sorted[j] <= sorted[i] + w) ++j;
      if (j - i > best_n) {
        best_n = j - i;
        best = i;
      }
    }
    near = sorted[best];
  } else {
    near = sorted[std::min(sorted.size() - 1,
                           static_cast<size_t>(lp.near_quantile * static_cast<double>(sorted.size())))];
  }
  const double window = car ? lp.window_car : lp.window_ped;
  std::vector<Eigen::Vector2d> cluster;
  std::vector<double> inv_z;
  Eigen::Vector2d sum = Eigen::Vector2d::Zero();
  for (size_t i = 0; i < ego.size(); ++i) {
    if (range[i] < near - 0.5 || range[i] > near + window) continue;
    sum += ego[i].head<2>();
    cluster.push_back(ego[i].head<2>());
    inv_z.push_back(1.0 / std::max(cam_z[i], 1e-3));
  }
  res.n_cluster = static_cast<int>(cluster.size());
  if (!inv_z.empty()) {
    auto median = [](std::vector<double> v) {
      const size_t k = v.size() / 2;
      std::nth_element(v.begin(), v.begin() + static_cast<long>(k), v.end());
      return v[k];
    };
    res.inv_z_med = median(inv_z);
    std::vector<double> dev(inv_z.size());
    for (size_t i = 0; i < inv_z.size(); ++i) dev[i] = std::abs(inv_z[i] - res.inv_z_med);
    res.inv_z_mad = median(dev);
  }
  if (res.n_cluster < lp.min_points) return res;
  const Eigen::Vector2d mean = sum / res.n_cluster;
  const Eigen::Vector2d dir = mean.normalized();
  const Eigen::Vector2d perp(-dir.y(), dir.x());
  const double offset = car ? lp.center_offset_car : lp.center_offset_ped;
  const double sa = lp.std_scale * (car ? lp.std_along_car : lp.std_along_ped);
  const double sc = lp.std_scale * (car ? lp.std_across_car : lp.std_across_ped);
  LiftedPoint out;
  if (car && lp.offset_model == LidarOffset::Extent) {
    std::vector<double> along(cluster.size()), across(cluster.size());
    for (size_t i = 0; i < cluster.size(); ++i) {
      along[i] = cluster[i].dot(dir);
      across[i] = cluster[i].dot(perp);
    }
    auto q = [](std::vector<double>& v, double f) {
      const size_t k = std::min(v.size() - 1, static_cast<size_t>(f * static_cast<double>(v.size())));
      std::nth_element(v.begin(), v.begin() + static_cast<long>(k), v.end());
      return v[k];
    };
    const double d_near = q(along, 0.05);
    const double c_lo = q(across, 0.05), c_hi = q(across, 0.95);
    const double L = lp.car_length, W = lp.car_width;
    const double side = std::clamp((c_hi - c_lo - W) / (L - W), 0.0, 1.0);
    const double behind = L / 2 - (L / 2 - W / 2) * side;
    out.ground = (d_near + behind + offset) * dir + 0.5 * (c_lo + c_hi) * perp;
  } else {
    out.ground = mean + offset * dir;
  }
  out.cov = sa * sa * dir * dir.transpose() + sc * sc * perp * perp.transpose();
  res.lifted = out;
  return res;
}

std::optional<LiftedPoint> late_fusion(const std::optional<LiftedPoint>& lidar,
                                       const std::optional<LiftedPoint>& camera,
                                       const LidarLiftParams& lp, bool* used_lidar) {
  bool use = lidar.has_value();
  if (use && camera && lp.check_rel > 0) {
    const double tol = std::max(lp.check_abs, lp.check_rel * camera->ground.norm());
    use = (lidar->ground - camera->ground).norm() <= tol;
  }
  if (used_lidar) *used_lidar = use;
  return use ? lidar : camera;
}

}  // namespace rt3d
