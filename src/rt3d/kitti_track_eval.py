"""KITTI tracking evaluation (HOTA / CLEAR / Identity via TrackEval, 2-D box benchmark) of the
C++ tracker on a split of the KITTI tracking training sequences.

    # Oracle detections (ground-truth boxes, optionally degraded): isolates lifting + tracking.
    python -m rt3d.kitti_track_eval --dets oracle --name oracle --out results/kitti/oracle.json
    # Detector output cached per sequence by `track run ... --dets-out <dir>/<seq>.txt`.
    python -m rt3d.kitti_track_eval --dets /scratch/.../dets_trt_fp16 --name trt_fp16 \
        --out results/kitti/trt_fp16.json

KITTI_ROOT (or --kitti-root) points at the folder with tracking/training (or at tracking/).
Work files (TrackEval GT folder, tracker outputs) go to --work, which should be outside $HOME.

TrackEval (https://github.com/JonathonLuiten/TrackEval, MIT) still uses np.float / np.int,
which NumPy >= 1.24 removed; the aliases are restored before importing it.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np

from rt3d.kitti import (TRACKING_TRAIN_SEQS, TRACKING_VAL_SEQS, kitti_root, sequence_length,
                        tracking_training_dir)

VARIANTS: dict[str, list[str]] = {
    "cv": [],
    "ctrv": ["--motion", "ctrv"],
    "cv_no_ego_comp": ["--no-ego-comp"],
    "cv_euclidean_gate": ["--euclidean-gate"],
    "cv_lift_height_prior": ["--lift", "height"],
    "cv_lift_fused": ["--lift", "fused"],
    "cv_min_hits_3": ["--min-hits", "3"],
}
CAMERA_VARIANTS = list(VARIANTS)

# M3b, need training/velodyne/<seq>/<frame>.bin. "{velodyne}" becomes that sequence's directory.
# fusion: LiDAR position (and LiDAR measurement noise) when the box has >= 5 clustered points,
# else the camera height-prior lift; only: boxes without enough points are dropped.
_LIDAR = ["--lidar-dir", "{velodyne}"]
VARIANTS.update({
    "cv_lidar_only": [*_LIDAR, "--lidar-mode", "only"],
    "cv_fusion": [*_LIDAR, "--lift", "height"],
    "ctrv_fusion": [*_LIDAR, "--lift", "height", "--motion", "ctrv"],
    "cv_fusion_32beams": [*_LIDAR, "--lift", "height", "--lidar-beams", "32"],
    "cv_fusion_16beams": [*_LIDAR, "--lift", "height", "--lidar-beams", "16"],
    "cv_lidar_only_16beams": [*_LIDAR, "--lidar-mode", "only", "--lidar-beams", "16"],
})
LIDAR_VARIANTS = [v for v in VARIANTS if v not in CAMERA_VARIANTS]

# Camera-only dense depth (stereo or monocular network, rt3d.depth_maps) as the point source of
# the same lifting code; "{depth}" becomes <--depth-root>/<seq>.u16.
_DEPTH = ["--depth-file", "{depth}"]
VARIANTS.update({
    "cv_depth_only": [*_DEPTH, "--lidar-mode", "only"],
    "cv_depth_fusion": [*_DEPTH, "--lift", "height"],
    "ctrv_depth_fusion": [*_DEPTH, "--lift", "height", "--motion", "ctrv"],
})
DEPTH_VARIANTS = ["cv_depth_only", "cv_depth_fusion", "ctrv_depth_fusion"]
_LIDAR_LOG = re.compile(r"lidar \(\w+, \d+ beams\): (\d+) boxes from LiDAR, (\d+) from camera, (\d+) scans missing")

DEFAULT_WORK = os.environ.get("RT3D_WORK", os.path.expandvars("/scratch/cse595f26_class_root/cse595f26_class/$USER/rt3d"))


def make_gt_folder(training: Path, seqs: list[str], gt: Path, split: str) -> None:
    (gt / "label_02").mkdir(parents=True, exist_ok=True)
    rows = []
    for s in seqs:
        link = gt / "label_02" / f"{s}.txt"
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(training / "label_02" / f"{s}.txt")
        rows.append(f"{s} empty 000000 {sequence_length(training, s):06d}")
    (gt / f"evaluate_tracking.seqmap.{split}").write_text("\n".join(rows) + "\n")


def run_tracker(track_bin: str, training: Path, seqs: list[str], dets: str, out_dir: Path,
                flags: list[str], depth_root: str | None = None) -> dict | None:
    """Runs track_dets per sequence; for LiDAR variants returns how many boxes used LiDAR."""
    out_dir.mkdir(parents=True, exist_ok=True)
    usage = None
    for s in seqs:
        det_file = training / "label_02" / f"{s}.txt" if dets == "oracle" else Path(dets) / f"{s}.txt"
        cmd = [track_bin, "--dets", str(det_file), "--calib", str(training / "calib" / f"{s}.txt"),
               "--oxts", str(training / "oxts" / f"{s}.txt"), "--out", str(out_dir / f"{s}.txt"),
               *[f.replace("{velodyne}", str(training / "velodyne" / s))
                  .replace("{depth}", f"{depth_root}/{s}.u16") for f in flags]]
        if depth_root is None and "{depth}" in " ".join(flags):
            raise SystemExit("depth variants need --depth-root")
        r = subprocess.run(cmd, check=True, capture_output=True, text=True)
        m = _LIDAR_LOG.search(r.stderr)
        if m:
            usage = usage or {"boxes_lidar": 0, "boxes_camera": 0, "scans_missing": 0}
            for k, g in zip(usage, m.groups()):
                usage[k] += int(g)
    if usage:
        n = usage["boxes_lidar"] + usage["boxes_camera"]
        usage["lidar_fraction"] = usage["boxes_lidar"] / n if n else None
    return usage


def _rows(path: Path) -> dict[tuple[int, str], list[list[float]]]:
    out: dict[tuple[int, str], list[list[float]]] = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        f = line.split()
        if len(f) < 17 or f[2] not in ("Car", "Pedestrian"):
            continue
        out.setdefault((int(f[0]), f[2]), []).append([float(x) for x in (f[6], f[7], f[8], f[9], f[13], f[15])])
    return out


def bev_error(training: Path, seqs: list[str], out_dir: Path) -> dict:
    """3-D quality of the tracks, which the 2-D box benchmark does not see: every output row is
    matched to the ground-truth box of its class with the highest image IoU (>= 0.5) in that
    frame, and the BEV distance between the track's position and the labelled 3-D location is
    collected (median / p90, by range for cars)."""
    def iou(a, b):
        iw = min(a[2], b[2]) - max(a[0], b[0])
        ih = min(a[3], b[3]) - max(a[1], b[1])
        if iw <= 0 or ih <= 0:
            return 0.0
        i = iw * ih
        return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)

    err = {"Car": [], "Pedestrian": []}
    rng = []
    for s in seqs:
        gt: dict[tuple[int, str], list[list[float]]] = {}
        for line in (training / "label_02" / f"{s}.txt").read_text().splitlines():
            f = line.split()
            if f[2] in ("Car", "Pedestrian"):
                gt.setdefault((int(f[0]), f[2]), []).append(
                    [float(x) for x in (f[6], f[7], f[8], f[9], f[13], f[15])])
        for key, rows in _rows(out_dir / f"{s}.txt").items():
            cands = gt.get(key, [])
            for r in rows:
                best = max(cands, key=lambda g: iou(r, g), default=None)
                if best is None or iou(r, best) < 0.5:
                    continue
                e = float(np.hypot(r[4] - best[4], r[5] - best[5]))
                err[key[1]].append(e)
                if key[1] == "Car":
                    rng.append((float(np.hypot(best[4], best[5])), e))
    res = {}
    for cls, v in err.items():
        v = np.array(v)
        res[cls.lower()] = {"n": int(v.size), "median_m": float(np.median(v)) if v.size else None,
                            "p90_m": float(np.quantile(v, 0.9)) if v.size else None}
    bins = {}
    for lo, hi in ((0, 20), (20, 40), (40, 80)):
        v = [e for r, e in rng if lo <= r < hi]
        bins[f"{lo}-{hi}m"] = float(np.median(v)) if v else None
    res["car"]["median_by_range_m"] = bins
    return res


def trackeval(gt: Path, trackers: Path, names: list[str], split: str) -> dict:
    for alias, typ in (("float", float), ("int", int), ("bool", bool)):
        if not hasattr(np, alias):
            setattr(np, alias, typ)
    import trackeval as te

    cfg = te.datasets.Kitti2DBox.get_default_dataset_config()
    cfg.update({"GT_FOLDER": str(gt), "TRACKERS_FOLDER": str(trackers), "TRACKERS_TO_EVAL": names,
                "SPLIT_TO_EVAL": split, "PRINT_CONFIG": False, "OUTPUT_FOLDER": str(trackers.parent / "trackeval_out")})
    ecfg = te.Evaluator.get_default_eval_config()
    ecfg.update({"PRINT_RESULTS": False, "PRINT_CONFIG": False, "TIME_PROGRESS": False,
                 "OUTPUT_SUMMARY": False, "OUTPUT_DETAILED": False, "PLOT_CURVES": False,
                 "USE_PARALLEL": False})
    res, msg = te.Evaluator(ecfg).evaluate(
        [te.datasets.Kitti2DBox(cfg)],
        [te.metrics.HOTA(), te.metrics.CLEAR(), te.metrics.Identity()])
    out = {}
    for name in names:
        r = res["Kitti2DBox"][name]["COMBINED_SEQ"]
        out[name] = {}
        for cls in ("car", "pedestrian"):
            h, c, i = r[cls]["HOTA"], r[cls]["CLEAR"], r[cls]["Identity"]
            out[name][cls] = {"HOTA": float(np.mean(h["HOTA"])), "DetA": float(np.mean(h["DetA"])),
                              "AssA": float(np.mean(h["AssA"])), "LocA": float(np.mean(h["LocA"])),
                              "MOTA": float(c["MOTA"]), "MOTP": float(c["MOTP"]),
                              "IDSW": int(c["IDSW"]), "Frag": int(c["Frag"]), "IDF1": float(i["IDF1"])}
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kitti-root", default=None)
    p.add_argument("--split", choices=("val", "train", "all"), default="val")
    p.add_argument("--dets", required=True, help="'oracle' or a directory of <seq>.txt detections")
    p.add_argument("--name", required=True)
    p.add_argument("--variants", default=",".join(CAMERA_VARIANTS),
                   help="comma list; 'lidar' expands to the M3b LiDAR variants")
    p.add_argument("--extra", default="", help="extra track_dets flags for every variant")
    p.add_argument("--track-bin", default="build/track_dets")
    p.add_argument("--depth-root", default=None, help="directory of <seq>.u16 depth maps")
    p.add_argument("--work", default=DEFAULT_WORK)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    training = tracking_training_dir(kitti_root(a.kitti_root))
    seqs = list({"val": TRACKING_VAL_SEQS, "train": TRACKING_TRAIN_SEQS,
                 "all": TRACKING_TRAIN_SEQS + TRACKING_VAL_SEQS}[a.split])
    seqs.sort()
    work = Path(a.work) / "kitti_track_eval"
    gt = work / f"gt_{a.split}"
    make_gt_folder(training, seqs, gt, a.split)
    trackers = work / "trackers" / a.name
    groups = {"lidar": LIDAR_VARIANTS, "depth": DEPTH_VARIANTS}
    variants = [x for v in a.variants.split(",") for x in groups.get(v, [v])]
    extra = a.extra.split() if a.extra else []
    usage = {}
    for v in variants:
        usage[v] = run_tracker(a.track_bin, training, seqs, a.dets, trackers / v / "data", VARIANTS[v] + extra,
                               a.depth_root)
    metrics = trackeval(gt, trackers, variants, a.split)
    bev = {v: bev_error(training, seqs, trackers / v / "data") for v in variants}
    res = {"name": a.name, "dets": a.dets, "split": a.split, "sequences": seqs, "extra_flags": extra,
           "depth_root": a.depth_root,
           "benchmark": "KITTI tracking 2D box (TrackEval Kitti2DBox), car + pedestrian",
           "variants": [{"name": v, "flags": VARIANTS[v], **metrics[v], "track_bev_error": bev[v],
                         **({"lidar_usage": usage[v]} if usage[v] else {})} for v in variants]}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2) + "\n")
    for v in variants:
        c, q = metrics[v]["car"], metrics[v]["pedestrian"]
        print(f"{a.name}/{v}: car HOTA {c['HOTA']:.3f} MOTA {c['MOTA']:.3f} IDF1 {c['IDF1']:.3f} "
              f"IDSW {c['IDSW']} | ped HOTA {q['HOTA']:.3f} MOTA {q['MOTA']:.3f} | "
              f"BEV err car {bev[v]['car']['median_m']} ped {bev[v]['pedestrian']['median_m']}")


if __name__ == "__main__":
    main()
