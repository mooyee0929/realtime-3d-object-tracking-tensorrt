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
