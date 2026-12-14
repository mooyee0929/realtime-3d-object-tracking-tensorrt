"""Tracker tuning without touching the evaluation data: leave-one-sequence-out on the 11
validation sequences with the real TensorRT FP16 detections.

For every configuration in the grid, track_dets runs on all validation sequences and TrackEval
scores each sequence once. For each held-out sequence the configuration with the best combined
score (mean of car and pedestrian HOTA) on the OTHER ten sequences is chosen and applied to the
held-out one; the eleven held-out outputs are then scored together. That number is the
unbiased estimate of "tuned tracker"; the best single configuration on all eleven (reported
next to it) is optimistic by construction.

    python scripts/tune_tracker.py --grid assoc --dets results/raw/kitti_dets/trt_fp16 \
        --base "--lift height" --out results/improve/tune_assoc.json [--workers 16]
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rt3d.kitti import TRACKING_VAL_SEQS, kitti_root, tracking_training_dir  # noqa: E402
from rt3d.kitti_track_eval import make_gt_folder  # noqa: E402

GRIDS = {
    # ByteTrack-style second stage x image-box IoU in the association cost.
    "assoc": {
        "--low-score-thr": [None, 0.1, 0.2, 0.3],
        "--iou-weight": [0, 2, 5],
        "--iou-gate": [0, 0.1],
    },
    # Filter and life-cycle parameters.
    "filter": {
        "--accel-std": [1.0, 2.0, 4.0],
        "--min-extra-cov": [0.05, 0.25],
        "--gate-chi2": [9.21, 13.8],
        "--max-misses": [3, 5],
        "--score-thr": [0.4, 0.5],
    },
}


def configs(grid: dict) -> list[list[str]]:
    keys = list(grid)
    out = []
    for vals in itertools.product(*(grid[k] for k in keys)):
        flags = []
        for k, v in zip(keys, vals):
            if v is not None:
                flags += [k, str(v)]
        out.append(flags)
    return out


def run_config(track_bin: str, training: Path, dets: Path, seqs: list[str], out: Path,
               flags: list[str], depth_root: str | None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for s in seqs:
        fl = [f.replace("{depth}", f"{depth_root}/{s}.u16") for f in flags]
        subprocess.run([track_bin, "--dets", str(dets / f"{s}.txt"),
                        "--calib", str(training / "calib" / f"{s}.txt"),
                        "--oxts", str(training / "oxts" / f"{s}.txt"),
                        "--out", str(out / f"{s}.txt"), *fl], check=True, capture_output=True)


def evaluate(gt: Path, trackers: Path, names: list[str], split: str, workers: int) -> dict:
    for alias, typ in (("float", float), ("int", int), ("bool", bool)):
        if not hasattr(np, alias):
            setattr(np, alias, typ)
    import trackeval as te

    cfg = te.datasets.Kitti2DBox.get_default_dataset_config()
    cfg.update({"GT_FOLDER": str(gt), "TRACKERS_FOLDER": str(trackers), "TRACKERS_TO_EVAL": names,
                "SPLIT_TO_EVAL": split, "PRINT_CONFIG": False,
                "OUTPUT_FOLDER": str(trackers.parent / "trackeval_out")})
    ecfg = te.Evaluator.get_default_eval_config()
    ecfg.update({"PRINT_RESULTS": False, "PRINT_CONFIG": False, "TIME_PROGRESS": False,
                 "OUTPUT_SUMMARY": False, "OUTPUT_DETAILED": False, "PLOT_CURVES": False,
                 "USE_PARALLEL": workers > 1, "NUM_PARALLEL_CORES": workers})
    res, _ = te.Evaluator(ecfg).evaluate([te.datasets.Kitti2DBox(cfg)],
                                        [te.metrics.HOTA(), te.metrics.CLEAR(), te.metrics.Identity()])
    return res["Kitti2DBox"]


def combine(per_seq: dict, seqs: list[str]) -> dict:
    """Combined car / pedestrian metrics over a subset of sequences (TrackEval's own combine)."""
    import trackeval as te

    metrics = {"HOTA": te.metrics.HOTA(), "CLEAR": te.metrics.CLEAR(), "Identity": te.metrics.Identity()}
    out = {}
    for cls in ("car", "pedestrian"):
        c = {m: metrics[m].combine_sequences({s: per_seq[s][cls][m] for s in seqs}) for m in metrics}
        out[cls] = {"HOTA": float(np.mean(c["HOTA"]["HOTA"])), "DetA": float(np.mean(c["HOTA"]["DetA"])),
                    "AssA": float(np.mean(c["HOTA"]["AssA"])), "LocA": float(np.mean(c["HOTA"]["LocA"])),
                    "MOTA": float(c["CLEAR"]["MOTA"]), "IDSW": int(c["CLEAR"]["IDSW"]),
                    "IDF1": float(c["Identity"]["IDF1"])}
    out["score"] = 0.5 * (out["car"]["HOTA"] + out["pedestrian"]["HOTA"])
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--grid", choices=sorted(GRIDS), required=True)
    p.add_argument("--dets", required=True)
    p.add_argument("--base", default="--lift height", help="flags shared by every configuration")
    p.add_argument("--fixed", default="", help="extra fixed flags, e.g. the result of another grid")
    p.add_argument("--depth-root", default=None)
    p.add_argument("--kitti-root", default=None)
    p.add_argument("--track-bin", default="build-improve/track_dets")
    p.add_argument("--work", default=os.path.expandvars("/scratch/cse584f26_class_root/cse584f26_class/$USER/rt3d_improve/tune"))
    p.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    p.add_argument("--out", required=True)
    a = p.parse_args()

    training = tracking_training_dir(kitti_root(a.kitti_root))
    seqs = sorted(TRACKING_VAL_SEQS)
    work = Path(a.work) / a.grid
    gt = work / "gt_val"
    make_gt_folder(training, seqs, gt, "val")
    trackers = work / "trackers"
    if trackers.exists():
        shutil.rmtree(trackers)
    base = a.base.split() + a.fixed.split()
    cfgs = configs(GRIDS[a.grid])
    names = [f"c{i:03d}" for i in range(len(cfgs))]
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(lambda nc: run_config(a.track_bin, training, Path(a.dets), seqs,
                                          trackers / nc[0] / "data", base + nc[1], a.depth_root),
                    zip(names, cfgs)))
    res = evaluate(gt, trackers, names, "val", a.workers)
    per_seq = {n: {s: res[n][s] for s in seqs} for n in names}
    all_scores = {n: combine(per_seq[n], seqs) for n in names}

    # Leave one sequence out: choose on ten, apply to the eleventh.
    chosen = {}
    for s in seqs:
        rest = [x for x in seqs if x != s]
        chosen[s] = max(names, key=lambda n: combine(per_seq[n], rest)["score"])
    loso_seq = {s: per_seq[chosen[s]][s] for s in seqs}
    loso = combine(loso_seq, seqs)
    # Paired bootstrap over sequences: LOSO-tuned minus default, combined HOTA per resample.
    rs = np.random.default_rng(0)
    diffs = {"car": [], "pedestrian": []}
    for _ in range(1000):
        pick = [seqs[i] for i in rs.integers(0, len(seqs), len(seqs))]
        # TrackEval combines by sequence name, so resampled duplicates get distinct keys.
        tuned = combine({f"{s}#{k}": loso_seq[s] for k, s in enumerate(pick)}, [f"{s}#{k}" for k, s in enumerate(pick)])
        base = combine({f"{s}#{k}": per_seq[names[0]][s] for k, s in enumerate(pick)}, [f"{s}#{k}" for k, s in enumerate(pick)])
        for c in diffs:
            diffs[c].append(tuned[c]["HOTA"] - base[c]["HOTA"])
    loso["hota_gain_vs_default_ci95"] = {c: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]
                                         for c, v in diffs.items()}
    loso["sequences_improved_car"] = sum(
        1 for s in seqs if combine({s: loso_seq[s]}, [s])["car"]["HOTA"] > combine({s: per_seq[names[0]][s]}, [s])["car"]["HOTA"])
    best_all = max(names, key=lambda n: all_scores[n]["score"])
    default = names[0]
    picks = {n: sum(1 for s in seqs if chosen[s] == n) for n in set(chosen.values())}
    most = max(picks, key=picks.get)
    result = {
        "grid": a.grid, "base_flags": base, "dets": a.dets, "sequences": seqs,
        "protocol": "leave-one-sequence-out over the 11 validation sequences; score = mean of car and pedestrian HOTA",
        "configs": {n: {"flags": c, **all_scores[n]} for n, c in zip(names, cfgs)},
        "default": {"name": default, "flags": cfgs[0], **all_scores[default]},
        "loso": {"chosen_per_heldout_seq": {s: chosen[s] for s in seqs}, **loso},
        "most_chosen": {"name": most, "flags": cfgs[names.index(most)], "times_chosen": picks[most],
                        **all_scores[most]},
        "best_on_all_val_optimistic": {"name": best_all, "flags": cfgs[names.index(best_all)],
                                       **all_scores[best_all]},
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(result, indent=2) + "\n")
    d, l, b = result["default"], result["loso"], result["best_on_all_val_optimistic"]
    print(f"default  car HOTA {d['car']['HOTA']:.3f} ped {d['pedestrian']['HOTA']:.3f}")
    print(f"LOSO     car HOTA {l['car']['HOTA']:.3f} ped {l['pedestrian']['HOTA']:.3f}")
    print(f"best-all car HOTA {b['car']['HOTA']:.3f} ped {b['pedestrian']['HOTA']:.3f}  {b['flags']}")
    print(f"most chosen ({picks[most]}/11): {result['most_chosen']['flags']}")


if __name__ == "__main__":
    main()
