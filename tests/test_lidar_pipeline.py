"""End-to-end check of the M3b LiDAR path on a synthetic KITTI-format sequence.

One car drives away from a static ego (12 m -> 19 m). Labels, calibration, OXTS and Velodyne
scans are geometrically consistent, so the C++ binaries can be checked against exact values:
`lift_eval` must place the car where the label says, and `track_dets --lidar-dir` must keep a
single identity with every box lifted from LiDAR. Needs the C++ build (build/), not torch.
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
BUILD = REPO / "build"
FX = FY = 721.5377
CX, CY = 609.5593, 172.854
# Velodyne -> camera: cam = A v + b (KITTI-like axes, camera 0.08 m below, 0.27 m behind).
A = np.array([[0.0, -1, 0], [0, 0, -1], [1, 0, 0]])
B = np.array([0.0, -0.08, -0.27])
H, W, L = 1.5, 1.6, 3.9  # car size [m]
X_CAM = 0.5              # lateral offset (camera x, right)
N_FRAMES = 10


def car_depth(frame: int) -> float:
    return 12.0 + 0.8 * frame


def project(p: np.ndarray) -> np.ndarray:
    return np.stack([CX + FX * p[:, 0] / p[:, 2], CY + FY * p[:, 1] / p[:, 2]], axis=1)


def write_sequence(root: Path) -> Path:
    tr = root / "training"
    for d in ("calib", "label_02", "oxts", "velodyne/0000"):
        (tr / d).mkdir(parents=True, exist_ok=True)
    p2 = f"{FX} 0 {CX} 0 0 {FY} {CY} 0 0 0 1 0"
    tr_velo = " ".join(f"{v:.6f}" for v in np.hstack([A, B[:, None]]).ravel())
    (tr / "calib/0000.txt").write_text(
        f"P0: {p2}\nP1: {p2}\nP2: {p2}\nP3: {p2}\nR_rect 1 0 0 0 1 0 0 0 1\nTr_velo_cam {tr_velo}\n"
        "Tr_imu_velo 1 0 0 0 0 1 0 0 0 0 1 0\n")
    (tr / "oxts/0000.txt").write_text(
        "\n".join("49.0 8.4 110 0 0 1.5707963 " + " ".join(["0"] * 24) for _ in range(N_FRAMES)) + "\n")
    labels = []
    for f in range(N_FRAMES):
        z = car_depth(f)
        corners = np.array([[X_CAM + sx * W / 2, 1.65 - sy * H, z + sz * L / 2]
                            for sx in (-1, 1) for sy in (0, 1) for sz in (-1, 1)])
        uv = project(corners)
        x1, y1 = uv.min(axis=0)
        x2, y2 = uv.max(axis=0)
        labels.append(f"{f} 0 Car 0 0 -1.57 {x1:.2f} {y1:.2f} {x2:.2f} {y2:.2f} "
                      f"{H} {W} {L} {X_CAM} 1.65 {z} 0")
        # Rear face of the car (10 cm grid) plus ground returns, in camera coordinates.
        gx, gy = np.meshgrid(np.arange(X_CAM - W / 2, X_CAM + W / 2 + 1e-6, 0.1),
                             np.arange(1.65 - H, 1.65 - 0.35 + 1e-6, 0.1))
        face = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, z - L / 2)], axis=1)
        qx, qz = np.meshgrid(np.arange(-2, 3.01, 0.25), np.arange(5, 40, 0.25))
        ground = np.stack([qx.ravel(), np.full(qx.size, 1.65), qz.ravel()], axis=1)
        cam = np.vstack([face, ground])
        velo = (cam - B) @ A  # A is orthonormal: v = A^T (cam - b)
        scan = np.hstack([velo, np.zeros((len(velo), 1))]).astype(np.float32)
        scan.tofile(tr / f"velodyne/0000/{f:06d}.bin")
    (tr / "label_02/0000.txt").write_text("\n".join(labels) + "\n")
    return tr


@pytest.fixture(scope="module")
def seq(tmp_path_factory) -> Path:
    for b in ("lift_eval", "track_dets"):
        if not (BUILD / b).exists():
            pytest.skip(f"build/{b} not built (make build)")
    return write_sequence(tmp_path_factory.mktemp("kitti_lidar"))


def test_lift_eval_places_the_car(seq: Path, tmp_path: Path) -> None:
    out = tmp_path / "lift.json"
    # The cluster is the rear face, so the exact face -> centre offset is L / 2.
    subprocess.run([str(BUILD / "lift_eval"), "--kitti-root", str(seq.parent), "--seqs", "0000",
                    "--out", str(out), "--lidar-offset-car", str(L / 2)], check=True)
    r = json.loads(out.read_text())
    assert r["scans"] == N_FRAMES and r["missing_scans"] == 0
    lidar = r["methods"]["lidar_64"]["car"]
    assert lidar["coverage"] == 1.0
    # The centre is pushed back along the viewing ray, not along the optical axis, so with the car
    # 0.5 m off-axis the estimate is ~L/2 * sin(atan(0.5 / z)) <= 0.1 m to the side.
    assert lidar["median_err_m"] < 0.12
    # Beam reduction keeps fewer points but this close the face is still covered.
    pts = r["car_points_in_box_median"]
    assert pts["64"] > pts["32"] > pts["16"] > 0
    assert r["methods"]["lidar_16"]["car"]["median_err_m"] < 0.15
    # Late fusion with full coverage equals the LiDAR estimate; the camera height prior
    # (true height 1.5 m = prior) is also close here, the ground plane is exact.
    assert r["methods"]["fusion_64"]["car"]["median_err_m"] == lidar["median_err_m"]
    assert r["methods"]["camera_ground"]["car"]["coverage"] == 1.0


@pytest.mark.parametrize("beams", [64, 16])
def test_track_dets_fusion_uses_lidar(seq: Path, tmp_path: Path, beams: int) -> None:
    out = tmp_path / "trk.txt"
    r = subprocess.run([str(BUILD / "track_dets"), "--dets", str(seq / "label_02/0000.txt"),
                        "--calib", str(seq / "calib/0000.txt"), "--oxts", str(seq / "oxts/0000.txt"),
                        "--out", str(out), "--lidar-dir", str(seq / "velodyne/0000"),
                        "--lidar-beams", str(beams), "--lift", "height"],
                       check=True, capture_output=True, text=True)
    m = re.search(r"(\d+) boxes from LiDAR, (\d+) from camera, (\d+) scans missing", r.stderr)
    assert m and m.groups() == (str(N_FRAMES), "0", "0"), r.stderr
    rows = [line.split() for line in out.read_text().splitlines()]
    assert len(rows) >= N_FRAMES - 2  # confirmed after min_hits
    assert len({row[1] for row in rows}) == 1


def test_track_dets_lidar_only_drops_boxes_without_points(seq: Path, tmp_path: Path) -> None:
    empty = tmp_path / "velodyne_empty"
    empty.mkdir()
    for f in range(N_FRAMES):
        np.zeros((0, 4), np.float32).tofile(empty / f"{f:06d}.bin")
    out = tmp_path / "trk.txt"
    base = [str(BUILD / "track_dets"), "--dets", str(seq / "label_02/0000.txt"),
            "--calib", str(seq / "calib/0000.txt"), "--out", str(out), "--lidar-dir", str(empty)]
    subprocess.run([*base, "--lidar-mode", "only"], check=True, capture_output=True)
    assert out.read_text() == ""
    r = subprocess.run(base, check=True, capture_output=True, text=True)  # fusion: camera fallback
    assert f"0 boxes from LiDAR, {N_FRAMES} from camera" in r.stderr
    assert out.read_text().strip()


def test_missing_scans_fall_back_to_camera(seq: Path, tmp_path: Path) -> None:
    """KITTI 0001 lacks scans for frames 177-180: both apps must count them and use the camera."""
    import shutil
    root = tmp_path / "kitti"
    shutil.copytree(seq, root / "training")
    for f in (3, 4):
        (root / f"training/velodyne/0000/{f:06d}.bin").unlink()
    out = tmp_path / "lift.json"
    subprocess.run([str(BUILD / "lift_eval"), "--kitti-root", str(root), "--seqs", "0000",
                    "--out", str(out)], check=True, capture_output=True)
    r = json.loads(out.read_text())
    assert r["scans"] == N_FRAMES - 2 and r["missing_scans"] == 2 and r["boxes_in_missing_scans"] == 2
    m = r["methods"]
    assert m["camera_ground"]["car"]["n_gt"] == N_FRAMES  # frames are still scored
    assert m["lidar_64"]["car"]["coverage"] == (N_FRAMES - 2) / N_FRAMES
    assert m["fusion_64"]["car"]["coverage"] == 1.0
    tr = root / "training"
    res = subprocess.run([str(BUILD / "track_dets"), "--dets", str(tr / "label_02/0000.txt"),
                          "--calib", str(tr / "calib/0000.txt"), "--out", str(tmp_path / "t.txt"),
                          "--lidar-dir", str(tr / "velodyne/0000"), "--lift", "height"],
                         check=True, capture_output=True, text=True)
    assert f"{N_FRAMES - 2} boxes from LiDAR, 2 from camera, 2 scans missing" in res.stderr
