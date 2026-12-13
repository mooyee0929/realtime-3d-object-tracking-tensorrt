"""README charts, drawn from the committed results/**/*.json (light and dark versions).

    python scripts/make_charts.py --out assets/

Every number in a chart is read from results/; nothing is typed in by hand.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

R = Path("results")

# Categorical slots in fixed order (validated light/dark set) and chart chrome per mode.
THEMES = {
    "light": dict(series=["#257de0", "#f47230", "#00b894", "#f2a600"], surface="#ffffff",
                  ink="#191919", ink2="#666666", grid="#e7e7e7", axis="#c2c2c2"),
    "dark": dict(series=["#338ced", "#e76624", "#00a888", "#d28e05"], surface="#191919",
                 ink="#efefef", ink2="#9c9c9c", grid="#303030", axis="#474747"),
}


def load(p: str) -> dict:
    return json.loads((R / p).read_text())


def style(ax, t, xgrid=False, ygrid=False):
    ax.set_facecolor(t["surface"])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(t["axis"])
        ax.spines[s].set_linewidth(1)
    ax.tick_params(colors=t["ink2"], labelsize=10, length=0, pad=6)
    if xgrid:
        ax.xaxis.grid(True, color=t["grid"], linewidth=1)
    if ygrid:
        ax.yaxis.grid(True, color=t["grid"], linewidth=1)
    ax.set_axisbelow(True)


def figure(t, w, h):
    fig, ax = plt.subplots(figsize=(w, h), dpi=150)
    fig.patch.set_facecolor(t["surface"])
    plt.rcParams["font.family"] = "DejaVu Sans"
    return fig, ax


def fig_legend(fig, t, handles_labels, y, ncol):
    h, l = zip(*handles_labels)
    lg = fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.005, y), frameon=False, fontsize=10,
                    ncol=ncol, handlelength=1.2, columnspacing=1.6)
    for txt in lg.get_texts():
        txt.set_color(t["ink2"])


def title(fig, ax, t, text, sub):
    fig.text(0.01, 0.97, text, ha="left", va="top", fontsize=13, fontweight="bold", color=t["ink"])
    fig.text(0.01, 0.905, sub, ha="left", va="top", fontsize=10, color=t["ink2"])


def legend(ax, t, handles_labels, loc="lower right", ncol=1):
    h, l = zip(*handles_labels)
    lg = ax.legend(h, l, loc=loc, frameon=False, fontsize=10, ncol=ncol, handlelength=1.2)
    for txt in lg.get_texts():
        txt.set_color(t["ink2"])


def latency_stages(t, out):
    runs = [("FP32", "trt_kitti_tesla_v100_pcie_16gb_fp32.json"),
            ("FP16", "trt_kitti_tesla_v100_pcie_16gb_fp16.json"),
            ("INT8", "trt_kitti_tesla_v100_pcie_16gb_int8.json")]
    stages = [("preprocess", "preprocess (C++)"), ("h2d", "copy to GPU"), ("compute", "TensorRT"),
              ("post", "copy back + postprocess")]
    fig, ax = figure(t, 8.0, 3.0)
    ax.set_xlim(0, 15)
    rows = []
    for i, (name, f) in enumerate(runs):
        lat = load(f"latency/{f}")["latency_ms"]
        v = {"preprocess": lat["preprocess"]["p50"], "h2d": lat["h2d"]["p50"],
             "compute": lat["compute"]["p50"], "post": lat["d2h"]["p50"] + lat["postprocess"]["p50"]}
        rows.append((name, v, lat["end_to_end"]["p50"]))
    gap = 0.03  # surface gap between stacked segments (ms units, ~2 px at this scale)
    for i, (name, v, e2e) in enumerate(rows):
        y = len(rows) - 1 - i
        left = 0.0
        for k, (key, _) in enumerate(stages):
            w = v[key]
            ax.barh(y, max(w - gap, 0), left=left, height=0.5, color=t["series"][k], linewidth=0)
            left += w
        ax.text(left + 0.15, y, f"{e2e:.1f} ms", va="center", fontsize=10, color=t["ink"])
    ax.set_yticks(range(len(rows)), [f"TensorRT {r[0]}" for r in reversed(rows)])
    ax.set_xlabel("median latency per frame (ms), KITTI 1280×384, batch 1, V100", color=t["ink2"],
                  fontsize=10)
    style(ax, t, xgrid=True)
    ax.spines["left"].set_visible(False)
    fig_legend(fig, t, [(Patch(color=t["series"][k]), lab) for k, (_, lab) in enumerate(stages)],
               y=0.80, ncol=4)
    title(fig, ax, t, "Where a frame's time goes", "Once the engine runs in FP16, C++ preprocessing is "
          "about half of the end-to-end time")
    fig.subplots_adjust(left=0.15, right=0.97, top=0.66, bottom=0.2)
    fig.savefig(out, facecolor=t["surface"])
    plt.close(fig)


def trt_batch(t, out):
    s = load("trt_profile/summary.json")
    precs = ["fp32", "fp16", "int8"]
    batches = sorted({r["batch"] for r in s["runs"]})
    fig, ax = figure(t, 8.0, 3.4)
    width = 0.24
    for k, p in enumerate(precs):
        xs, ys = [], []
        for j, b in enumerate(batches):
            r = next(r for r in s["runs"] if r["batch"] == b and r["precision"] == p)
            xs.append(j + (k - 1) * (width + 0.02))
            ys.append(1000.0 / r["per_image_ms"])
        ax.bar(xs, ys, width=width, color=t["series"][k], linewidth=0, label=p.upper())
        for x, y in zip(xs, ys):
            ax.text(x, y + 8, f"{y:.0f}", ha="center", va="bottom", fontsize=9, color=t["ink2"])
    ax.set_xticks(range(len(batches)), [f"batch {b}" for b in batches])
    ax.set_ylabel("images / s (GPU compute only)", color=t["ink2"], fontsize=10)
    style(ax, t, ygrid=True)
    ax.spines["left"].set_visible(False)
    e = s["engines_b1"]["int8"]
    legend(ax, t, [(plt.Rectangle((0, 0), 1, 1, color=t["series"][k]), p.upper())
                   for k, p in enumerate(precs)], loc="upper left")
    title(fig, ax, t, "TensorRT throughput by precision and batch size (trtexec, V100)",
          f"INT8 is no faster than FP16: only {e['layers_by_output_precision']['int8']} of "
          f"{e['layers']} layers run in INT8 ({e['time_share_by_precision']['int8'] * 100:.0f}% "
          "of GPU time)")
    fig.subplots_adjust(left=0.1, right=0.98, top=0.78, bottom=0.1)
    fig.savefig(out, facecolor=t["surface"])
    plt.close(fig)


def hota(t, out):
    names = [("cv", "constant velocity"), ("ctrv", "CTRV motion model"),
             ("cv_lift_height_prior", "height-prior lift"),
             ("cv_fusion", "+ LiDAR fusion, 64 beams"), ("cv_fusion_32beams", "+ LiDAR fusion, 32 beams"),
             ("cv_fusion_16beams", "+ LiDAR fusion, 16 beams"), ("cv_lidar_only", "LiDAR only, 64 beams")]
    srcs = [("ground-truth boxes", ["oracle_clean.json", "oracle_clean_lidar.json"]),
            ("TensorRT FP16 detections", ["track_trt_fp16.json", "track_trt_fp16_lidar.json"])]
    fig, ax = figure(t, 8.0, 4.4)
    h = 0.36
    for k, (label, files) in enumerate(srcs):
        vals = {}
        for f in files:
            for v in load(f"kitti/{f}")["variants"]:
                vals.setdefault(v["name"], v["car"]["HOTA"])
        for i, (key, _) in enumerate(names):
            y = len(names) - 1 - i + (0.2 if k == 0 else -0.2)
            ax.barh(y, vals[key], height=h, color=t["series"][k], linewidth=0)
            ax.text(vals[key] + 0.008, y, f"{vals[key]:.3f}", va="center", fontsize=9,
                    color=t["ink"] if k == 1 else t["ink2"])
    ax.set_yticks(range(len(names)), [n for _, n in reversed(names)])
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("car HOTA (TrackEval, 2-D boxes), 11 KITTI validation sequences", color=t["ink2"],
                  fontsize=10)
    style(ax, t, xgrid=True)
    ax.spines["left"].set_visible(False)
    fig_legend(fig, t, [(plt.Rectangle((0, 0), 1, 1, color=t["series"][k]), lab)
                        for k, (lab, _) in enumerate(srcs)], y=0.86, ncol=2)
    title(fig, ax, t, "Tracking quality by tracker variant",
          "The detector, not the tracker, sets most of the gap; LiDAR improves positions more than "
          "2-D-box HOTA")
    fig.subplots_adjust(left=0.27, right=0.97, top=0.80, bottom=0.12)
    fig.savefig(out, facecolor=t["surface"])
    plt.close(fig)


def lidar_error(t, out):
    m = load("kitti/lift_val.json")["methods"]
    beams = [64, 32, 16]
    fig, ax = figure(t, 8.0, 3.6)
    series = [("LiDAR only", "lidar"), ("camera + LiDAR fusion", "fusion")]
    for k, (lab, key) in enumerate(series):
        ys = [m[f"{key}_{b}"]["car"]["median_err_m"] for b in beams]
        ax.plot(range(3), ys, color=t["series"][k], linewidth=2, solid_capstyle="round",
                marker="o", markersize=8, markeredgecolor=t["surface"], markeredgewidth=2)
        ax.text(2.1, ys[-1], f"{lab}  {ys[-1]:.2f} m", va="center", fontsize=10, color=t["ink"])
    cam = m["camera_height_prior"]["car"]["median_err_m"]
    ax.axhline(cam, color=t["ink2"], linewidth=1.5, linestyle=(0, (6, 4)))
    ax.text(-0.15, cam + 0.04, f"camera only (height prior)  {cam:.2f} m", va="bottom", fontsize=10,
            color=t["ink"])
    ax.set_xticks(range(3), [f"{b} beams" for b in beams])
    ax.set_xlim(-0.2, 3.5)
    ax.set_ylim(0, cam * 1.2)
    ax.set_ylabel("car median BEV error (m)", color=t["ink2"], fontsize=10)
    style(ax, t, ygrid=True)
    ax.spines["left"].set_visible(False)
    cov = ", ".join(f"{m[f'lidar_{b}']['car']['coverage'] * 100:.0f}%" for b in beams)
    title(fig, ax, t, "Car position error: camera vs LiDAR",
          f"Ground-truth 2-D boxes, {load('kitti/lift_val.json')['scans']} validation frames; fewer beams "
          f"= dropped rings. LiDAR only covers {cov} of cars (fusion: all)")
    fig.subplots_adjust(left=0.1, right=0.97, top=0.8, bottom=0.1)
    fig.savefig(out, facecolor=t["surface"])
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="assets")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for mode, t in THEMES.items():
        sfx = "" if mode == "light" else "_dark"
        latency_stages(t, out / f"latency_stages{sfx}.png")
        trt_batch(t, out / f"trt_batch{sfx}.png")
        hota(t, out / f"hota{sfx}.png")
        lidar_error(t, out / f"lidar_error{sfx}.png")
    print("wrote charts to", out)


if __name__ == "__main__":
    main()
