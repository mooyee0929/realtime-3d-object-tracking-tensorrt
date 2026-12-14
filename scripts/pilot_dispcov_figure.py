"""Calibration figure of the DispCov pilot from results/pilot_dispcov/calibration.json.

    python scripts/pilot_dispcov_figure.py [--src sgbm]
Top row: empirical coverage of the 90% Mahalanobis ellipse per range bin (val, TensorRT FP16
detections), car and pedestrian. Bottom row: empirical vs nominal coverage (reliability
curve) on stereo-source detections. Writes results/pilot_dispcov/calibration_<src>.png.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
# reference categorical palette, slots 1-4 in fixed order
SERIES = [("M0_repo", "shipped R", "#257de0"), ("M1_fixed", "fixed R", "#f47230"),
          ("M2cal", "range heuristic + conformal", "#00b894"), ("M3cal", "DispCov + conformal", "#f2a600")]
BINS = ("<20m", "20-40m", ">=40m")
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src", default="sgbm")
    p.add_argument("--dir", default=str(ROOT / "results/pilot_dispcov"))
    a = p.parse_args()
    cal = json.loads((Path(a.dir) / "calibration.json").read_text())
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
                         "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, ax = plt.subplots(2, 2, figsize=(9.5, 6.6))
    for col, cls in enumerate(("car", "pedestrian")):
        A = ax[0, col]
        w = 0.19
        for k, (v, lab, c) in enumerate(SERIES):
            r = cal[f"{a.src}/val_trt/{v}/{cls}/all"]
            ys = [r[b]["cov90"] if b in r else np.nan for b in BINS]
            x = np.arange(3) + (k - 1.5) * w
            A.bar(x, ys, w - 0.03, color=c, label=lab, zorder=3)
        A.axhline(0.9, color=TEXT, lw=1, ls="--", zorder=4)
        A.text(-0.5, 0.905, "target 0.90", ha="left", va="bottom", color=TEXT2, fontsize=8)
        ns = [cal[f"{a.src}/val_trt/M0_repo/{cls}/all"].get(b, {}).get("n", 0) for b in BINS]
        A.set_xticks(range(3), [f"{b}\n(n={n})" for b, n in zip(BINS, ns)])
        A.set_ylim(0, 1.05)
        A.set_ylabel("coverage of 90% ellipse")
        A.set_title(f"{cls}: 90% coverage by range (val, TensorRT dets)", color=TEXT, fontsize=10, loc="left")
        A.grid(axis="y", color=GRID, zorder=0)
        B = ax[1, col]
        nom = np.linspace(0.05, 0.95, 19)
        B.plot([0, 1], [0, 1], color=TEXT2, lw=1, ls="--")
        for v, lab, c in SERIES:
            r = cal[f"{a.src}/val_trt/{v}/{cls}/stereo"]["pooled"]
            B.plot(nom, r["coverage_curve"], color=c, lw=2, label=lab)
            B.plot(nom[-1], r["coverage_curve"][-1], "o", ms=5, color=c, mec="white", mew=1.5)
        B.set_xlim(0, 1)
        B.set_ylim(0, 1.02)
        B.set_xlabel("nominal coverage")
        B.set_ylabel("empirical coverage")
        n = cal[f"{a.src}/val_trt/M0_repo/{cls}/stereo"]["pooled"]["n"]
        B.set_title(f"{cls}: reliability, stereo-source boxes (n={n})", color=TEXT, fontsize=10, loc="left")
        B.grid(color=GRID)
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = Path(a.dir) / f"calibration_{a.src}.png"
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == "__main__":
    main()
