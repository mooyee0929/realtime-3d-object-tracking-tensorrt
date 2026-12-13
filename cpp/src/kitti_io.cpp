#include "rt3d/kitti_io.hpp"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace rt3d {

PinholeCamera read_kitti_calib(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open calib " + path);
  std::string line;
  while (std::getline(f, line)) {
    std::istringstream ss(line);
    std::string key;
    ss >> key;
    if (key != "P2:" && key != "P2") continue;
    double p[12];
    for (double& v : p)
      if (!(ss >> v)) throw std::runtime_error("malformed P2 in " + path);
    PinholeCamera cam;
    cam.fx = p[0];
    cam.cx = p[2];
    cam.fy = p[5];
    cam.cy = p[6];
    return cam;
  }
  throw std::runtime_error("no P2 in " + path);
}

std::vector<Pose2> oxts_to_poses(const std::vector<std::vector<double>>& oxts) {
  constexpr double kEarthRadius = 6378137.0;
  std::vector<Pose2> poses;
  if (oxts.empty()) return poses;
  const double scale = std::cos(oxts[0][0] * M_PI / 180.0);
  auto merc = [&](double lat, double lon) {
    const double mx = scale * lon * M_PI * kEarthRadius / 180.0;
    const double my = scale * kEarthRadius * std::log(std::tan((90.0 + lat) * M_PI / 360.0));
    return std::pair<double, double>(mx, my);
  };
  const auto [x0, y0] = merc(oxts[0][0], oxts[0][1]);
  for (const auto& o : oxts) {
    if (o.size() < 6) throw std::runtime_error("OXTS line with fewer than 6 values");
    const auto [mx, my] = merc(o[0], o[1]);
    poses.push_back({mx - x0, my - y0, o[5]});
  }
  return poses;
}

std::vector<Pose2> read_oxts_poses(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open oxts " + path);
  std::vector<std::vector<double>> rows;
  std::string line;
  while (std::getline(f, line)) {
    std::istringstream ss(line);
    std::vector<double> r;
    double v;
    while (ss >> v) r.push_back(v);
    if (!r.empty()) rows.push_back(std::move(r));
  }
  return oxts_to_poses(rows);
}

}  // namespace rt3d

namespace rt3d {

std::string format_kitti_track_row(const KittiTrackRow& r, const PinholeCamera& cam) {
  static const char* kNames[] = {"Car", "Pedestrian", "Cyclist"};
  static const double kDims[3][3] = {{1.53, 1.63, 3.88}, {1.76, 0.66, 0.84}, {1.74, 0.60, 1.76}};
  const int c = (r.cls >= 0 && r.cls < 3) ? r.cls : 0;
  // Camera coordinates of the bottom centre (KITTI location convention).
  const Eigen::Vector3d p = ground_to_camera(cam, r.ego_pos);
  const double alpha = -std::atan2(p.x(), p.z());  // viewing angle with unknown heading
  char buf[256];
  std::snprintf(buf, sizeof(buf),
                "%d %d %s -1 -1 %.4f %.2f %.2f %.2f %.2f %.2f %.2f %.2f %.2f %.2f %.2f %.4f %.4f",
                r.frame, r.id, kNames[c], alpha, r.x1, r.y1, r.x2, r.y2, kDims[c][0], kDims[c][1],
                kDims[c][2], p.x(), p.y(), p.z(), 0.0, r.score);
  return buf;
}

}  // namespace rt3d

namespace rt3d {

int kitti_class(const std::string& t) {
  if (t == "Car") return 0;
  if (t == "Pedestrian") return 1;
  if (t == "Cyclist") return 2;
  return -1;
}

std::vector<KittiBox> read_kitti_boxes(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open " + path);
  std::vector<KittiBox> out;
  std::string line;
  while (std::getline(f, line)) {
    std::istringstream ss(line);
    KittiBox b{};
    double trunc, alpha;
    if (!(ss >> b.frame >> b.track_id >> b.type >> trunc >> b.occluded >> alpha >> b.x1 >> b.y1 >>
          b.x2 >> b.y2))
      continue;
    double skip;
    for (int k = 0; k < 7; ++k) ss >> skip;  // h w l x y z ry
    if (!(ss >> b.score)) b.score = 1.0f;
    b.cls = kitti_class(b.type);
    out.push_back(b);
  }
  return out;
}

std::string format_kitti_detection(int frame, int cls, float x1, float y1, float x2, float y2,
                                   float score) {
  static const char* kNames[] = {"Car", "Pedestrian", "Cyclist"};
  char buf[200];
  std::snprintf(buf, sizeof(buf),
                "%d -1 %s -1 -1 -10 %.2f %.2f %.2f %.2f -1 -1 -1 -1000 -1000 -1000 -10 %.4f", frame,
                kNames[(cls >= 0 && cls < 3) ? cls : 0], x1, y1, x2, y2, score);
  return buf;
}

}  // namespace rt3d
