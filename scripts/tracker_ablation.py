"""One row per tracker change, each measured against the same baseline on the 11 validation
sequences with the cached TensorRT FP16 detections.

Every configuration is run once (the tracker is deterministic); the uncertainty that matters is
which sequences happen to be in the split, so each row carries a paired bootstrap over sequences
(1000 resamples, 95% interval of the HOTA gain vs the first row) and the number of sequences on
which car HOTA went up. The 3-D quality of the output tracks (BEV error to the labelled centre,
which the 2-D box benchmark does not see) is reported next to the HOTA decomposition.

    python scripts/tracker_ablation.py --configs configs.json --out results/improve/tracker_ablation.json

configs.json: [["name", "flags ..."], ...]; the first entry is the baseline. "{depth:NAME}"
in the flags becomes <--depth-base>/NAME/<seq>.u16.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rt3d.kitti import TRACKING_VAL_SEQS, kitti_root, tracking_training_dir  # noqa: E402
from rt3d.kitti_track_eval import bev_error, make_gt_folder  # noqa: E402
from tune_tracker import combine, evaluate  # noqa: E402

DEPTH_BASE = "/scratch/cse584f26_class_root/cse584f26_class/$USER/rt3d_improve/depth"


def expand(flags: str, seq: str, depth_base: str) -> list[str]:
    out = []
    for f in flags.split():
        if f.startswith("{depth:") and f.endswith("}"):
            f = f"{depth_base}/{f[7:-1]}/{seq}.u16"
        out.append(f)
    return out


def run(track_bin: str, training: Path, dets: Path, seqs: list[str], out: Path, flags: str,
        depth_base: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for s in seqs:
        subprocess.run([track_bin, "--dets", str(dets / f"{s}.txt"),
                        "--calib", str(training / "calib" / f"{s}.txt"),
                        "--oxts", str(training / "oxts" / f"{s}.txt"),
                        "--out", str(out / f"{s}.txt"), *expand(flags, s, depth_base)],
                       check=True, capture_output=True)


def bootstrap(per_seq: dict, a: str, b: str, seqs: list[str], n: int = 1000) -> dict:
    rs = np.random.default_rng(0)
    diffs = {"car": [], "pedestrian": []}
    for _ in range(n):
        pick = [seqs[i] for i in rs.integers(0, len(seqs), len(seqs))]
        keys = [f"{s}#{k}" for k, s in enumerate(pick)]
        ra = combine({k: per_seq[a][s] for k, s in zip(keys, pick)}, keys)
        rb = combine({k: per_seq[b][s] for k, s in zip(keys, pick)}, keys)
        for c in diffs:
            diffs[c].append(ra[c]["HOTA"] - rb[c]["HOTA"])
    return {c: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))] for c, v in diffs.items()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--configs", required=True)
    p.add_argument("--dets", default="results/raw/kitti_dets/trt_fp16")
    p.add_argument("--depth-base", default=os.path.expandvars(DEPTH_BASE))
    p.add_argument("--kitti-root", default=None)
    p.add_argument("--track-bin", default="build-improve/track_dets")
    p.add_argument("--work", default=os.path.expandvars(
        "/scratch/cse584f26_class_root/cse584f26_class/$USER/rt3d_improve/ablation"))
    p.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    p.add_argument("--out", required=True)
    a = p.parse_args()

    cfgs = [(n, f) for n, f in json.loads(Path(a.configs).read_text())]
    names = [n for n, _ in cfgs]
    training = tracking_training_dir(kitti_root(a.kitti_root))
    seqs = sorted(TRACKING_VAL_SEQS)
    work = Path(a.work)
    gt = work / "gt_val"
    make_gt_folder(training, seqs, gt, "val")
    trackers = work / "trackers"
    if trackers.exists():
        shutil.rmtree(trackers)
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(lambda c: run(a.track_bin, training, Path(a.dets), seqs, trackers / c[0] / "data",
                                  c[1], a.depth_base), cfgs))
    res = evaluate(gt, trackers, names, "val", a.workers)
    per_seq = {n: {s: res[n][s] for s in seqs} for n in names}
    base = names[0]
    rows = []
    for n, f in cfgs:
        r = {"name": n, "flags": f, **combine(per_seq[n], seqs),
             "bev_error": bev_error(training, seqs, trackers / n / "data")}
        if n != base:
            r["hota_gain_vs_baseline_ci95"] = bootstrap(per_seq, n, base, seqs)
            r["sequences_improved"] = {
                c: sum(1 for s in seqs if combine({s: per_seq[n][s]}, [s])[c]["HOTA"]
                       > combine({s: per_seq[base][s]}, [s])[c]["HOTA"]) for c in ("car", "pedestrian")}
        rows.append(r)
        ci = r.get("hota_gain_vs_baseline_ci95", {})
        print(f"{n:28s} car HOTA {r['car']['HOTA']:.3f} DetA {r['car']['DetA']:.3f} "
              f"AssA {r['car']['AssA']:.3f} LocA {r['car']['LocA']:.3f} IDSW {r['car']['IDSW']:4d} | "
              f"ped HOTA {r['pedestrian']['HOTA']:.3f} | car BEV med {r['bev_error']['car']['median_m']:.2f} m"
              + (f" | CI car {ci['car'][0]:+.3f}..{ci['car'][1]:+.3f}" if ci else ""))
    out = {"dets": a.dets, "sequences": seqs, "baseline": base,
           "protocol": "single deterministic run per configuration; paired bootstrap over the 11 "
                       "validation sequences (1000 resamples) for the HOTA gain vs the baseline",
           "rows": rows}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
