// KITTI raw/tracking file formats needed by the C++ runtime: camera calibration (P2) and
// OXTS GPS/IMU packets converted to planar ego poses (Mercator projection as in the devkit).
#pragma once

#include <string>
#include <vector>

#include "rt3d/lifting.hpp"
#include "rt3d/tracker.hpp"

namespace rt3d {

// Reads P2 (left colour camera) from a KITTI tracking/object calib file into a camera model.
// Image size and camera height are not in the file and are left at their defaults.
PinholeCamera read_kitti_calib(const std::string& path);

// One OXTS line per frame: lat lon alt roll pitch yaw ... Returns world_from_ego poses with
// the first frame at the origin (x east, y north, yaw = heading from east, counter-clockwise).
std::vector<Pose2> oxts_to_poses(const std::vector<std::vector<double>>& oxts);
std::vector<Pose2> read_oxts_poses(const std::string& path);

}  // namespace rt3d

namespace rt3d {

// One line of a KITTI tracking result file (the format TrackEval's KITTI 2D box benchmark
// reads): frame id type truncated occluded alpha x1 y1 x2 y2 h w l x y z ry score.
// The 3-D fields come from the BEV track (camera coordinates, flat ground, nominal size).
struct KittiTrackRow {
  int frame, id, cls;  // cls: 0 Car, 1 Pedestrian, 2 Cyclist
  float x1, y1, x2, y2, score;
  Eigen::Vector2d ego_pos;  // track position in the current ego frame
};
std::string format_kitti_track_row(const KittiTrackRow& r, const PinholeCamera& cam);

}  // namespace rt3d

namespace rt3d {

// A 2-D box read from a KITTI tracking-format file (ground-truth label_02 or detections).
struct KittiBox {
  int frame, track_id, cls;  // cls: 0 Car, 1 Pedestrian, 2 Cyclist, -1 other types
  std::string type;
  int occluded;
  float x1, y1, x2, y2, score;  // score = 1 for ground truth
  // 3-D box in the rectified camera frame (label files; -1 / -1000 placeholders in detections):
  // dimensions h w l [m], bottom-centre location x y z [m], rotation ry [rad].
  float h3 = -1, w3 = -1, l3 = -1, x3 = -1000, y3 = -1000, z3 = -1000, ry = -10;
};
int kitti_class(const std::string& type);
std::vector<KittiBox> read_kitti_boxes(const std::string& path);
// Detection line: frame -1 type -1 -1 -10 x1 y1 x2 y2 -1 -1 -1 -1000 -1000 -1000 -10 score.
std::string format_kitti_detection(int frame, int cls, float x1, float y1, float x2, float y2,
                                   float score);

}  // namespace rt3d
