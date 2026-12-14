// KITTI Velodyne HDL-64E support for the LiDAR comparison (M3b): point-cloud reading,
// projection into the left colour camera, an approximate laser-ring index for beam-reduction
// studies, and box lifting from the in-box points (late camera-LiDAR fusion uses this when a
// box has enough points and falls back to the camera estimate otherwise).
#pragma once

#include <Eigen/Core>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "rt3d/lifting.hpp"

namespace rt3d {

// Velodyne -> rectified camera-0 frame, and the camera-2 projection.
struct LidarCalib {
  Eigen::Matrix3d R_rect = Eigen::Matrix3d::Identity();
  Eigen::Matrix<double, 3, 4> Tr_velo_cam = Eigen::Matrix<double, 3, 4>::Zero();
  Eigen::Matrix<double, 3, 4> P2 = Eigen::Matrix<double, 3, 4>::Zero();
  // Rectified camera-frame point (x right, y down, z forward) from a Velodyne point.
  Eigen::Vector3d velo_to_rect(const Eigen::Vector3d& p_velo) const;
};

// Reads R_rect / Tr_velo_cam / P2 from a tracking calib file (also accepts the object-benchmark
// spellings R0_rect: and Tr_velo_to_cam:).
LidarCalib read_lidar_calib(const std::string& path);

// A KITTI .bin scan: float32 x y z reflectance per point. Throws if the file is missing.
std::vector<Eigen::Vector4f> read_velodyne_bin(const std::string& path);

// Approximate HDL-64E laser ring (0 = top, 63 = bottom) from the elevation angle seen from
// the sensor origin. Nominal layout: upper block of 32 lasers from +2.0 to -8.33 deg
// (1/3 deg pitch), lower block of 32 from -8.83 to -24.33 deg (1/2 deg pitch). It ignores
// the per-laser offsets of the real calibration, so it is a binning, not the true laser id.
int hdl64_ring(const Eigen::Vector3f& p_velo);

// Keeps rings 0, k, 2k, ... with k = 64 / beams (beams in {64, 32, 16, 8, ...}).
bool keep_ring(int ring, int beams);

struct ImagePoint {
  Eigen::Vector3d cam;  // rectified camera frame [m]
  double u, v;          // camera-2 pixel
};

// Projects a scan into the image: keeps points at least `min_depth` in front of the camera,
// inside the image, and on a kept ring for `beams`.
std::vector<ImagePoint> project_scan(const std::vector<Eigen::Vector4f>& scan,
                                     const LidarCalib& calib, int width, int height,
                                     int beams = 64, double min_depth = 1.0);

// Which in-box points form the object: the cluster behind the near-quantile range (Near), or
// behind the start of the densest range window (Mode; robust to road points in front of the
// object that pass the flat-ground filter on sloped roads).
enum class LidarCluster { Near, Mode };
// Cluster -> object centre: a fixed offset along the ray behind the cluster mean (Fixed), or,
// for cars, an offset from the near surface that depends on how wide the visible cluster is
// across the ray (Extent): about W/2 when the side is visible, L/2 for a rear or front view.
enum class LidarOffset { Fixed, Extent };

struct LidarLiftParams {
  LidarCluster cluster = LidarCluster::Near;
  LidarOffset offset_model = LidarOffset::Fixed;
  double peak_window_car = 1.0, peak_window_ped = 0.5;  // Mode: density window [m]
  double car_length = 3.9, car_width = 1.6;             // Extent: mean KITTI car [m]
  int min_points = 5;              // fewer clustered points -> no LiDAR estimate
  double shrink = 0.1;             // ignore this fraction of the box on every side
  double ground_clearance = 0.3;   // drop points lower than this above the ground [m]
  double near_quantile = 0.1;      // robust near-surface depth
  double window_car = 3.0;         // cluster depth window behind the near surface [m]
  double window_ped = 1.0;         // also cyclists
  double center_offset_car = 1.0;  // along-ray offset [m] (Extent: added to the model's)
  double center_offset_ped = 0.15;
  double std_along_car = 0.5, std_across_car = 0.3;  // measurement noise [m]
  double std_along_ped = 0.25, std_across_ped = 0.2;
  double std_scale = 1.0;  // multiplies both noise terms
  // Late fusion consistency check: the LiDAR estimate is used only if it lies within
  // max(check_abs, check_rel * camera range) of the camera estimate (0 = no check).
  double check_rel = 0.0, check_abs = 1.0;
};

struct LidarLift {
  int n_in_box = 0;     // points inside the shrunk box above the ground
  int n_cluster = 0;    // points in the near-surface cluster
  int n_valid_box = 0;  // points inside the shrunk box before the ground filter
  // Robust statistics of 1/z (camera depth) over the clustered points, for disparity-based
  // uncertainty (disparity = f b / z): median and median absolute deviation [1/m].
  double inv_z_med = 0.0, inv_z_mad = 0.0;
  std::optional<LiftedPoint> lifted;  // set when n_cluster >= min_points
};

// Command-line overrides shared by the apps: --lidar-min-points N, --lidar-offset-car M,
// --lidar-offset-ped M, --lidar-std-car ALONG,ACROSS, --lidar-std-ped ALONG,ACROSS,
// --lidar-cluster near|mode, --lidar-offset-model fixed|extent, --lidar-std-scale K,
// --lidar-check-rel F, --lidar-check-abs M.
// Returns false if `flag` is not one of them; `next` yields the flag's value.
bool parse_lidar_flag(const std::string& flag, const std::function<std::string()>& next,
                      LidarLiftParams& lp);

// Lifts box (x1, y1, x2, y2) of class `cls` (0 car, 1 pedestrian, 2 cyclist) from the
// projected points: in-box, above-ground points are sorted by forward distance, the cluster
// within the class window behind the near-quantile depth is averaged in the ego ground plane,
// and the centre is pushed back along the viewing ray. The covariance is diag(along^2,
// across^2) rotated to the ray.
LidarLift lift_box_lidar(const PinholeCamera& cam, const std::vector<ImagePoint>& pts, double x1,
                         double y1, double x2, double y2, int cls, const LidarLiftParams& lp);

// Late camera-LiDAR fusion: the LiDAR estimate when there is one and it passes the
// consistency check against the camera estimate, else the camera estimate. `used_lidar`
// (optional) reports which one was returned.
std::optional<LiftedPoint> late_fusion(const std::optional<LiftedPoint>& lidar,
                                       const std::optional<LiftedPoint>& camera,
                                       const LidarLiftParams& lp, bool* used_lidar = nullptr);

}  // namespace rt3d
