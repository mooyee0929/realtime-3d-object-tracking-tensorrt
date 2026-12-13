"""Fits and selects the LiDAR lifting design on the KITTI training sequences (scripts/kitti_lidar.sh).

    lidar_design.py calibrate <lift_eval json with offset-0 variants>
        -> prints --lidar-variants spec with each design's fitted car / pedestrian offset
           (minus the median along-ray bias)
    lidar_design.py choose <lift_eval json with calibrated variants> <spec>
        -> prints the track_dets / lift_eval flags of the design with the lowest mean error
           over all classes, with its noise (robust error spread along / across the ray)
    lidar_design.py choose-fusion <out json> <kitti_track_eval json> ...
        -> late-fusion runs on the training sequences, one per (noise scale, consistency
           check); prints the flags of the run with the best mean of car and pedestrian HOTA
           and writes all scores to <out json>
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


def flag_value(flags: list[str], name: str) -> str:
    return flags[flags.index(name) + 1]


def choose_fusion(out: str, paths: list[str]) -> str:
    rows = []
    for path in paths:
        d = json.load(open(path))
        v = d["variants"][0]
        flags = d["extra_flags"]
        rows.append({"std_scale": float(flag_value(flags, "--lidar-std-scale")),
                     "check_rel": float(flag_value(flags, "--lidar-check-rel")),
                     "car_HOTA": v["car"]["HOTA"], "ped_HOTA": v["pedestrian"]["HOTA"],
                     "score": 0.5 * (v["car"]["HOTA"] + v["pedestrian"]["HOTA"]),
                     "lidar_fraction": (v.get("lidar_usage") or {}).get("lidar_fraction")})
    rows.sort(key=lambda r: (r["std_scale"], r["check_rel"]))
    best = max(rows, key=lambda r: r["score"])
    json.dump({"split": "train", "dets": "oracle", "variant": "cv_fusion", "runs": rows, "chosen": best},
              open(out, "w"), indent=2)
    return f"--lidar-std-scale {best['std_scale']:g} --lidar-check-rel {best['check_rel']:g}"


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "calibrate":
        print(calibrate(sys.argv[2]))
    elif cmd == "choose":
        print(choose(sys.argv[2], sys.argv[3]))
    else:
        print(choose_fusion(sys.argv[2], sys.argv[3:]))
