"""README figures added with the calibrated depth fusion (light and dark, same palette and chrome
as scripts/make_charts.py and scripts/make_improve_figures.py):

  improve_summary      before / after panel for "Results at a glance"
  improve_int8         detector p50 latency vs KITTI AP per engine, INT8 layer counts annotated
  improve_meas_model   HOTA, BEV-HOTA and ID-switch changes vs the PR #4 tracker, 95% CIs
  improve_calibration  coverage of the 90% measurement ellipse by range (held-out sequences)
  improve_bev_tracks   world-frame trajectories on validation sequence 0001, frames 255-344

    python scripts/make_meas_model_figures.py --out assets

Reads results/improve/{summary,meas_model,meas_model_calibration}.json,
results/improve/meas_model_tracks/ and the KITTI labels and OXTS of sequence 0001 ($KITTI_ROOT).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from make_charts import THEMES, fig_legend, style  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from rt3d.kitti import oxts_to_poses, parse_tracking_labels  # noqa: E402

I = Path("results/improve")
KITTI_ROOT = Path(os.environ.get("KITTI_ROOT", "/scratch/cse584f26_class_root/cse584f26_class/fsyang/kitti/tracking"))
SEQ, START, STOP = "0001", 255, 344
plt.rcParams["font.family"] = "DejaVu Sans"


def jload(p: Path) -> dict:
    return json.loads(p.read_text())


def new_fig(t, w, h, *args, **kw):
    fig, ax = plt.subplots(*args, figsize=(w, h), dpi=150, **kw)
    fig.patch.set_facecolor(t["surface"])
    return fig, ax


def heading(fig, t, text, sub=None):
    fig.text(0.01, 0.975, text, ha="left", va="top", fontsize=13, fontweight="bold", color=t["ink"])
    if sub:
        fig.text(0.01, 0.905, sub, ha="left", va="top", fontsize=9.5, color=t["ink2"])


# ----------------------------------------------------------------------------- at a glance
def chart_summary(t, out):
    dep = jload(I / "summary.json")["deploy"]["tesla_v100_pcie_16gb"]["latency"]
    mm = jload(I / "meas_model.json")["sources"]["sgbm"]["results"]
    a, b, f = mm["a_main"], mm["b_pr4"], mm["F2cal_loso"]
    panels = [
        ("Detector latency", "V100 FP16, p50 (ms)", dep["fp16_host"]["p50_ms"], dep["fp16_graph"]["p50_ms"], "{:.2f}", False),
        ("Car HOTA", "default tracker", a["car_HOTA"], b["car_HOTA"], "{:.3f}", True),
        ("Car ID switches", "default tracker", a["car_IDSW"], b["car_IDSW"], "{:.0f}", False),
        ("Car position error", "median (m), opt-in", a["car_pos_err_median_m"], f["car_pos_err_median_m"], "{:.2f}", False),
        ("Ped. position error", "median (m), opt-in", a["pedestrian_pos_err_median_m"],
         f["pedestrian_pos_err_median_m"], "{:.2f}", False),
    ]
    fig, axes = new_fig(t, 8.6, 3.2, 1, len(panels))
    before_c = t["axis"]
    for ax, (name, sub, v0, v1, fmt, higher) in zip(axes, panels):
        ax.bar([0], [v0], width=0.72, color=before_c, linewidth=0)
        ax.bar([1], [v1], width=0.72, color=t["series"][0], linewidth=0)
        top = max(v0, v1)
        for x, v in ((0, v0), (1, v1)):
            ax.text(x, v + top * 0.03, fmt.format(v), ha="center", va="bottom", fontsize=10,
                    color=t["ink"], fontweight="bold" if x == 1 else "normal")
        ch = (v1 - v0) / v0
        ax.text(0.5, -0.06, f"{ch:+.0%}" + (" (better)" if (ch > 0) == higher else ""),
                transform=ax.transAxes, ha="center", va="top", fontsize=9.5, color=t["ink2"])
        ax.set_ylim(0, top * 1.22)
        ax.set_xlim(-0.6, 1.6)
        ax.set_xticks([])
        ax.set_yticks([])
        style(ax, t)
        ax.spines["left"].set_visible(False)
        ax.set_title(f"{name}\n{sub}", loc="center", fontsize=9.5, color=t["ink"], pad=6)
    fig_legend(fig, t, [(plt.Rectangle((0, 0), 1, 1, color=before_c), "original baseline (main)"),
                        (plt.Rectangle((0, 0), 1, 1, color=t["series"][0]), "after this round")],
               y=0.895, ncol=2)
    heading(fig, t, "Before and after, KITTI tracking validation (11 sequences)")
    fig.text(0.01, 0.02, "Position error: opt-in calibrated SGBM stereo fusion, leave-one-sequence-out fit "
             f"(its car ID switches: {f['car_IDSW']}). HOTA and ID switches: default (retuned) tracker.", fontsize=8.5, color=t["ink2"], ha="left")
    fig.subplots_adjust(left=0.02, right=0.99, top=0.62, bottom=0.2, wspace=0.25)
    fig.savefig(out, facecolor=t["surface"])
    plt.close(fig)


# ----------------------------------------------------------------------------- INT8
def chart_int8(t, out):
    dep = jload(I / "summary.json")["deploy"]
    pts = [  # gpu tag, slot, engine, label, marker, label offset (points)
        ("tesla_v100_pcie_16gb", 0, "fp16", "V100 FP16", "o", (8, 6)),
        ("tesla_v100_pcie_16gb", 0, "qdq_conv", "V100 Q/DQ conv", "D", (-10, 8)),
        ("tesla_v100_pcie_16gb", 0, "qdq_convmm", "V100 Q/DQ conv+MatMul", "^", (-10, 9)),
        ("nvidia_a100_80gb_pcie", 1, "fp16", "A100 FP16", "o", (8, 6)),
        ("nvidia_a100_80gb_pcie", 1, "int8", "A100 INT8 (implicit)", "s", (8, -16)),
        ("nvidia_a100_80gb_pcie", 1, "qdq_conv", "A100 Q/DQ conv", "D", (8, -16)),
        ("nvidia_a100_80gb_pcie", 1, "qdq_convmm", "A100 Q/DQ conv+MatMul", "^", (8, 9)),
    ]
    fig, ax = new_fig(t, 8.6, 4.4)
    for tag, slot, eng, lab, mk, off in pts:
        g = dep[tag]
        x, y = g["latency"][f"{eng}_graph"]["p50_ms"], g["accuracy"][eng]["AP"]
        L = g["layers"][eng]
        ax.plot([x], [y], mk, color=t["series"][slot], markersize=9, markeredgecolor=t["surface"],
                markeredgewidth=2, zorder=3)
        ha = "left" if off[0] > 0 else "right"
        ax.annotate(f"{lab}\n{L['int8']} of {L['layers']} layers INT8", (x, y), xytext=off,
                    textcoords="offset points", ha=ha, va="bottom" if off[1] > 0 else "top", fontsize=8.5,
                    color=t["ink"], linespacing=1.15)
    ax.set_xlim(1.5, 7.0)
    ax.set_ylim(0.325, 0.405)
    ax.set_xlabel("end-to-end p50 latency, CUDA-graph path (ms per frame, mean of 3 runs)", color=t["ink2"], fontsize=9.5)
    ax.set_ylabel("KITTI detection AP", color=t["ink2"], fontsize=10)
    style(ax, t, xgrid=True, ygrid=True)
    fig_legend(fig, t, [(Line2D([0], [0], color=t["series"][s], marker="o", linestyle="none", markersize=7), lab)
                        for s, lab in ((0, "Tesla V100 (no INT8 tensor cores)"), (1, "A100 MIG 3g.40gb"))],
               y=0.9, ncol=2)
    heading(fig, t, "INT8 pays off only on the A100: latency vs accuracy per engine")
    fig.subplots_adjust(left=0.1, right=0.98, top=0.8, bottom=0.12)
    fig.savefig(out, facecolor=t["surface"])
    plt.close(fig)


# ----------------------------------------------------------------------------- calibrated fusion
def chart_meas_model(t, out):
    mm = jload(I / "meas_model.json")["sources"]
    rows = [("(a) original tracker (main)", "sgbm", "b_pr4 - a_main", -1),
            ("(b) + calibrated SGBM", "sgbm", "F2cal_loso - b_pr4", 1),
            ("(b) + calibrated GMStereo (SF)", "gm_sceneflow", "F2cal_loso - b_pr4", 1)]
    b = mm["sgbm"]["results"]["b_pr4"]
    mets = [("BEV_HOTA", "BEV-HOTA", "{:+.2f}"), ("HOTA", "HOTA (2-D)", "{:+.2f}"), ("IDSW", "ID switches", "{:+.0f}")]
    cls = [("car", 0, 0.14), ("pedestrian", 1, -0.14)]
    fig, axes = new_fig(t, 8.6, 3.9, 1, 3, sharey=True)
    for ax, (m, mlab, fmt) in zip(axes, mets):
        for i, (lab, src, key, sign) in enumerate(rows):
            y = len(rows) - 1 - i
            for c, slot, dy in cls:
                d = mm[src]["deltas"][key][f"{c}_{m}"]
                v, (lo, hi) = sign * d["delta"], sorted(sign * np.array(d["ci95"]))
                ax.plot([lo, hi], [y + dy, y + dy], color=t["series"][slot], linewidth=2, solid_capstyle="round")
                ax.plot([v], [y + dy], "o", color=t["series"][slot], markersize=8, markeredgecolor=t["surface"],
                        markeredgewidth=2)
        ax.axvline(0, color=t["ink2"], linewidth=1)
        style(ax, t, xgrid=True)
        ax.spines["left"].set_visible(False)
        ref = f"car {b['car_' + m]:.3f}, ped {b['pedestrian_' + m]:.3f}" if m != "IDSW" else \
            f"car {b['car_IDSW']}, ped {b['pedestrian_IDSW']}"
        better = "lower is better" if m == "IDSW" else "higher is better"
        ax.set_title(f"{mlab}, {better}\n(b) = {ref}", loc="left", fontsize=8.5, color=t["ink"], pad=6)
        ax.tick_params(axis="x", labelsize=9)
    axes[0].set_yticks(range(len(rows)), [r[0] for r in reversed(rows)], fontsize=9.5)
    axes[0].set_ylim(-0.6, len(rows) - 0.4)
    fig_legend(fig, t, [(Line2D([0], [0], color=t["series"][s], linewidth=2, marker="o", markersize=6), c)
                        for c, s, _ in cls], y=0.895, ncol=2)
    heading(fig, t, "Change vs the PR #4 tracker (b), leave-one-sequence-out fit")
    fig.text(0.01, 0.02, "dot = all 11 validation sequences; line = 95% paired bootstrap interval over sequences",
             fontsize=8.5, color=t["ink2"], ha="left")
    fig.subplots_adjust(left=0.255, right=0.985, top=0.66, bottom=0.14, wspace=0.14)
    fig.savefig(out, facecolor=t["surface"])
    plt.close(fig)


def chart_calibration(t, out, src="sgbm", min_n=30):
    cal = jload(I / "meas_model_calibration.json")
    res, ranges = cal["sources"][src], cal["ranges"]
    series = [("shipped", "late fusion as on main (fixed stereo noise)", 0),
              ("range_fit", "range model, maximum likelihood", 1),
              ("calibrated", "range model + conformal scale (--meas-model)", 2)]
    fig, axes = new_fig(t, 8.6, 3.9, 1, 2, sharey=True)
    w = 0.26
    for ax, c in zip(axes, ("car", "pedestrian")):
        keep = [r for r in ranges if res["shipped"][c][r]["n"] >= min_n]
        for k, (key, _, slot) in enumerate(series):
            ys = [res[key][c][r]["coverage90"] for r in keep]
            ax.bar(np.arange(len(keep)) + (k - 1) * w, ys, width=w, color=t["series"][slot],
                   edgecolor=t["surface"], linewidth=1.5)
        ax.axhline(0.9, color=t["ink"], linewidth=1, linestyle=(0, (5, 3)))
        ax.text(-0.5, 0.915, "target 0.90", ha="left", va="bottom", fontsize=8.5, color=t["ink2"])
        ax.set_xticks(range(len(keep)), [f"{r.replace('-', '–').replace('m', ' m')}\nn = {res['shipped'][c][r]['n']}"
                                         for r in keep], fontsize=9)
        ax.set_ylim(0, 1.05)
        style(ax, t, ygrid=True)
        ax.spines["left"].set_visible(False)
        ax.set_title(c, loc="left", fontsize=10, color=t["ink"], pad=6)
    axes[0].set_ylabel("share of labels inside the 90% ellipse", color=t["ink2"], fontsize=9.5)
    fig_legend(fig, t, [(plt.Rectangle((0, 0), 1, 1, color=t["series"][s]), lab) for _, lab, s in series],
               y=0.895, ncol=2)
    heading(fig, t, "Measurement noise calibration by range (SGBM, held-out sequences)")
    fig.subplots_adjust(left=0.09, right=0.985, top=0.68, bottom=0.14, wspace=0.08)
    fig.savefig(out, facecolor=t["surface"])
    plt.close(fig)


def read_tracks(p: Path) -> dict:
    out = defaultdict(list)
    for line in p.read_text().splitlines():
        f = line.split()
        if f and f[2] in ("Car", "Pedestrian"):
            out[int(f[1])].append((int(f[0]), float(f[13]), float(f[15])))
    return out


def chart_bev_tracks(t, out):
    tr = KITTI_ROOT / "training"
    poses = oxts_to_poses(np.loadtxt(tr / "oxts" / f"{SEQ}.txt"))
    x0, y0, yaw0 = poses[START]
    c0, s0 = np.cos(yaw0), np.sin(yaw0)

    def view(fr, xc, zc):
        """Camera point at frame fr -> start-frame ego view (x right, y forward)."""
        x, y, yaw = poses[fr]
        c, s = np.cos(yaw), np.sin(yaw)
        wx, wy = x + c * zc + s * xc, y + s * zc - c * xc
        dx, dy = wx - x0, wy - y0
        f, l = c0 * dx + s0 * dy, -s0 * dx + c0 * dy
        return f, l

    gt = defaultdict(list)
    for o in parse_tracking_labels(tr / "label_02" / f"{SEQ}.txt"):
        if o.type in ("Car", "Pedestrian") and START <= o.frame <= STOP:
            gt[o.track_id].append(view(o.frame, o.location[0], o.location[2]))
    ego = [view(fr, 0.0, 0.0) for fr in range(START, STOP + 1)]
    runs = [("PR #4 tracker (b): height prior only", "b_pr4", 1),
            ("(b) + SGBM calibrated fusion (--meas-model)", "F2cal_loso", 0)]
    fig, axes = new_fig(t, 8.6, 6.4, 2, 1, sharex=True, sharey=True)
    allp = np.array([p for v in gt.values() for p in v] + ego)
    for ax, (title, key, slot) in zip(axes, runs):
        for v in gt.values():
            v = np.array(v)
            ax.plot(v[:, 0], v[:, 1], color=t["ink2"], linewidth=4.5, alpha=0.35, solid_capstyle="round")
        trk = read_tracks(I / "meas_model_tracks" / f"{SEQ}_sgbm_{key}.txt")
        for pts in trk.values():
            q = np.array([view(fr, x, z) for fr, x, z in pts if START <= fr <= STOP])
            if len(q) > 1:
                ax.plot(q[:, 0], q[:, 1], color=t["series"][slot], linewidth=1.5)
        e = np.array(ego)
        ax.plot(e[:, 0], e[:, 1], color=t["ink"], linewidth=1.5, linestyle=(0, (4, 3)))
        ax.plot([e[0, 0]], [e[0, 1]], ">", color=t["ink"], markersize=8)
        ax.set_aspect("equal")
        style(ax, t, xgrid=True, ygrid=True)
        ax.set_title(title, loc="left", fontsize=9.5, color=t["ink"], pad=6)
        ax.tick_params(labelsize=8.5)
    pad = 6
    axes[0].set_xlim(allp[:, 0].min() - pad, allp[:, 0].max() + pad)
    axes[0].set_ylim(allp[:, 1].min() - pad, allp[:, 1].max() + pad)
    for ax in axes:
        ax.set_ylabel("metres left", color=t["ink2"], fontsize=9)
    axes[1].set_xlabel(f"metres forward of the ego car at frame {START}", color=t["ink2"], fontsize=9)
    fig_legend(fig, t, [(Line2D([0], [0], color=t["ink2"], linewidth=4.5, alpha=0.35), "labelled trajectory (ground truth)"),
                        (Line2D([0], [0], color=t["series"][1], linewidth=1.5), "track, default"),
                        (Line2D([0], [0], color=t["series"][0], linewidth=1.5), "track, --meas-model"),
                        (Line2D([0], [0], color=t["ink"], linewidth=1.5, linestyle=(0, (4, 3)), marker=">",
                                markersize=6), "ego car path")], y=0.94, ncol=4)
    heading(fig, t, f"Tracks in the world frame, validation sequence {SEQ}, frames {START}–{STOP} (9 s)")
    fig.subplots_adjust(left=0.08, right=0.99, top=0.84, bottom=0.08, hspace=0.22)
    fig.savefig(out, facecolor=t["surface"])
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="assets")
    a = ap.parse_args()
    out = Path(a.out)
    for mode, t in THEMES.items():
        sfx = "" if mode == "light" else "_dark"
        chart_summary(t, out / f"improve_summary{sfx}.png")
        chart_int8(t, out / f"improve_int8{sfx}.png")
        chart_meas_model(t, out / f"improve_meas_model{sfx}.png")
        chart_calibration(t, out / f"improve_calibration{sfx}.png")
        chart_bev_tracks(t, out / f"improve_bev_tracks{sfx}.png")
    print("wrote charts to", out)


if __name__ == "__main__":
    main()
