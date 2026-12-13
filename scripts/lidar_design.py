"""Fits and selects the LiDAR lifting design on the KITTI training sequences (scripts/kitti_lidar.sh).

    lidar_design.py calibrate <lift_eval json with offset-0 variants>
        -> prints --lidar-variants spec with each design's fitted car / pedestrian offset
           (minus the median along-ray bias)
    lidar_design.py choose <lift_eval json with calibrated variants> <spec>
        -> prints the track_dets / lift_eval flags of the design with the lowest mean error
           over all classes, with its noise (robust error spread along / across the ray)
"""

from __future__ import annotations

import json
import sys

DESIGNS = ["near:fixed", "mode:fixed", "near:extent", "mode:extent"]


def method(design: str) -> str:
    return "lidar64_" + design.replace(":", "_")


def calibrate(path: str) -> str:
    m = json.load(open(path))["methods"]
    return ",".join(f"{d}:{-m[method(d)]['car']['along_bias_m']:.3f}:"
                    f"{-m[method(d)]['pedestrian']['along_bias_m']:.3f}" for d in DESIGNS)


def choose(path: str, spec: str) -> str:
    cal = {}
    for v in spec.split(","):
        cluster, model, car, ped = v.split(":")
        cal[f"{cluster}:{model}"] = (car, ped)
    m = json.load(open(path))["methods"]
    best = min(cal, key=lambda d: m[method(d)]["all"]["mean_err_m"])
    cluster, model = best.split(":")
    out = ["--lidar-cluster", cluster, "--lidar-offset-model", model,
           "--lidar-offset-car", cal[best][0], "--lidar-offset-ped", cal[best][1]]
    for cls, flag in (("car", "car"), ("pedestrian", "ped")):
        r = m[method(best)][cls]
        out += [f"--lidar-std-{flag}", f"{max(0.1, r['along_std_m']):.3f},{max(0.1, r['across_std_m']):.3f}"]
    return " ".join(out)


if __name__ == "__main__":
    cmd = sys.argv[1]
    print(calibrate(sys.argv[2]) if cmd == "calibrate" else choose(sys.argv[2], sys.argv[3]))
