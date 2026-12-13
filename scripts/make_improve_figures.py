"""Before / after charts and tables for the "Improvements" README section, read from
results/improve/**/*.json (light and dark versions, same palette as scripts/make_charts.py).

    python scripts/make_improve_figures.py --out assets/ --summary results/improve/summary.json

Every number is read from results/; nothing is typed in by hand.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from make_charts import THEMES, fig_legend, style  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from trt_profile_summary import layer_table  # noqa: E402

R = Path("results")
I = R / "improve"
BINS = ["0-20m", "20-40m", "40-80m"]
DEPTH = {"sgbm": "SGBM stereo (OpenCV)", "gm_sceneflow": "GMStereo, Scene Flow weights",
         "gm_kitti15": "GMStereo, KITTI 2015 weights", "dav2_small": "Depth Anything V2 metric (S)"}
# GMStereo's KITTI 2015 weights were fine-tuned on frames that are pixel-identical to frames of
# the tracking validation sequences (results/improve/kitti15_overlap.json): reported, flagged,
# never used for a headline number or chart.
LEAKED = {"gm_kitti15"}
GPUS = {"tesla_v100_pcie_16gb": "V100", "nvidia_a100_80gb_pcie": "A100 MIG 3g.40gb"}


def jload(p: Path) -> dict:
    return json.loads(p.read_text())


def mean3(paths: list[Path], key: str, stat: str) -> float | None:
    v = [jload(p)["latency_ms"][key][stat] for p in paths if p.exists()]
    return float(np.mean(v)) if v else None


# ----------------------------------------------------------------------------- data
def lifting() -> dict:
    base = jload(R / "kitti/lift_val.json")["methods"]

    def per_box(m: dict) -> dict:
        c = m["car"]
        return {"car_coverage": c["coverage"], "car_median_m": c["median_err_m"], "car_p90_m": c["p90_err_m"],
                "car_median_by_range_m": {b: m[f"car_{b}"]["median_err_m"] for b in BINS},
                "ped_median_m": m["pedestrian"]["median_err_m"]}

    rows = {"camera_height_prior": {"label": "camera, height prior (before)", **per_box(base["camera_height_prior"])},
            "lidar64_fusion": {"label": "camera + LiDAR 64 fusion (reference)", **per_box(base["fusion_64"])}}
    for k, lab in DEPTH.items():
        d = I / "lift" / k
        if not (d / "lift_val.json").exists():
            continue
        m = jload(d / "lift_val.json")["methods"]
        meta = jload(d / "depth_meta.json")
        ps = meta["per_seq"].values()
        ms = sum(v["frames"] * v["ms_per_frame"] for v in ps) / sum(v["frames"] for v in ps)
        flag = {"possibly_leaked": True} if k in LEAKED else {}
        rows[f"{k}_only"] = {"label": f"{lab}, depth only", **per_box(m["lidar_64"]), **flag}
        rows[f"{k}_fusion"] = {"label": f"{lab} + height prior fusion", **per_box(m["fusion_64"]), **flag,
                               "depth_ms_per_frame": round(ms, 1),
                               "depth_device": "CPU, 1 core" if k == "sgbm" else "V100 fp16"}
    return rows


def tracker() -> dict:
    ab = jload(I / "tracker_ablation.json")
    rows = {}
    for r in ab["rows"]:
        b = r["bev_error"]
        rows[r["name"]] = {
            "flags": r["flags"],
            **{f"{c}_{m}": r[c][m] for c in ("car", "pedestrian") for m in ("HOTA", "DetA", "AssA", "LocA", "IDSW")},
            "car_track_bev_median_m": b["car"]["median_m"],
            "car_track_bev_by_range_m": b["car"]["median_by_range_m"],
            "ped_track_bev_median_m": b["pedestrian"]["median_m"],
            "hota_gain_ci95": r.get("hota_gain_vs_baseline_ci95"),
            "sequences_improved": r.get("sequences_improved"),
            **({"possibly_leaked": True} if any(k in r["name"] for k in LEAKED) else {})}
    lid = {v["name"]: v for v in jload(I / "lift/lidar_ref_track_trt_fp16.json")["variants"]}["cv_fusion"]
    rows["lidar64_fusion_reference"] = {
        **{f"{c}_{m}": lid[c][m] for c in ("car", "pedestrian") for m in ("HOTA", "DetA", "AssA", "LocA", "IDSW")},
        "car_track_bev_median_m": lid["track_bev_error"]["car"]["median_m"],
        "car_track_bev_by_range_m": lid["track_bev_error"]["car"]["median_by_range_m"],
        "ped_track_bev_median_m": lid["track_bev_error"]["pedestrian"]["median_m"]}
    loso = {g: jload(I / f"tune_{g}.json") for g in ("assoc", "filter")}
    return {"rows": rows, "loso": {g: {"chosen_per_heldout_seq": d["loso"]["chosen_per_heldout_seq"],
                                      "car_HOTA": d["loso"]["car"]["HOTA"],
                                      "ped_HOTA": d["loso"]["pedestrian"]["HOTA"],
                                      "most_chosen_flags": d["most_chosen"]["flags"],
                                      "times_chosen": d["most_chosen"]["times_chosen"]}
                                  for g, d in loso.items()}}


def deploy() -> dict:
    out = {}
    for tag, gname in GPUS.items():
        d = I / "deploy" / tag
        if not d.exists():
            continue
        g = {"gpu": gname, "latency": {}, "concurrency": {}, "layers": {}, "accuracy": {}}
        for p in ("fp32", "fp16", "int8", "qdq_conv", "qdq_convmm"):
            for mode in ("host", "device", "graph"):
                fs = [d / f"lat_{p}_{mode}_r{r}.json" for r in (1, 2, 3)]
                if not any(f.exists() for f in fs):
                    continue
                runs = [jload(f) for f in fs if f.exists()]
                e2e50 = [r["latency_ms"]["end_to_end"]["p50"] for r in runs]
                g["latency"][f"{p}_{mode}"] = {
                    "p50_ms": float(np.mean(e2e50)), "p50_ms_runs": e2e50,
                    "p99_ms": mean3(fs, "end_to_end", "p99"),
                    "preprocess_p50_ms": mean3(fs, "preprocess", "p50"),
                    "h2d_p50_ms": mean3(fs, "h2d", "p50"), "compute_p50_ms": mean3(fs, "compute", "p50"),
                    "fps": float(np.mean([r["throughput_fps"] for r in runs]))}
            lp = d / f"layers_{p}.json"
            if lp.exists():
                t = layer_table(lp)
                g["layers"][p] = {"layers": len(t),
                                  "int8": sum(1 for v in t.values() if v["precision"] == "int8")}
            for kind in ("det", "track"):
                f = d / f"{kind}_{p}_graph.json"
                if f.exists():
                    j = jload(f)
                    if kind == "det":
                        g["accuracy"].setdefault(p, {}).update(
                            {"AP": j["AP"], "car_AP70": j["per_class"]["Car"]["AP70"]}
                            if "per_class" in j else {"AP": j.get("AP")})
                    else:
                        v = {x["name"]: x for x in j["variants"]}["cv_lift_height_prior"]
                        g["accuracy"].setdefault(p, {}).update(
                            {"car_HOTA": v["car"]["HOTA"], "ped_HOTA": v["pedestrian"]["HOTA"]})
        for mode in ("host", "graph"):
            for w in (1, 2, 3):
                f = d / f"conc_fp16_{mode}_w{w}.json"
                if f.exists():
                    c = jload(f)["concurrent"]
                    g["concurrency"][f"{mode}_w{w}"] = {"fps": c["fps"], "p50_ms": c["latency_ms"]["p50"],
                                                        "p99_ms": c["latency_ms"]["p99"]}
        par = d / "parity_fp16_graph_vs_host.json"
        if par.exists():
            g["parity_fp16_graph_vs_host"] = jload(par)
        for q in ("conv", "convmm"):
            f = d / f"qdq_{q}.json"
            if f.exists():
                g.setdefault("qdq_models", {})[q] = jload(f)
        out[tag] = g
    return out


# ----------------------------------------------------------------------------- charts
def chart_lift(t, lift, trk, out):
    series = [("height prior (before)", "camera_height_prior", "baseline", 1),
              ("SGBM stereo", "sgbm_fusion", "depth_fusion_sgbm", 3),
              ("GMStereo, Scene Flow weights", "gm_sceneflow_fusion", "depth_fusion_gm_sceneflow", 2),
              ("LiDAR 64 fusion (reference)", "lidar64_fusion", "lidar64_fusion_reference", 0)]
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.9), dpi=150, sharey=True)
    fig.patch.set_facecolor(t["surface"])
    panels = [("Labelled 2-D boxes, one estimate per box", lambda s: lift[s[1]]["car_median_by_range_m"]),
              ("Tracker output, TensorRT FP16 detections", lambda s: trk[s[2]]["car_track_bev_by_range_m"])]
    ymax = 0
    for ax, (ptitle, get) in zip(axes, panels):
        for lab, k1, k2, slot in series:
            ys = [get((lab, k1, k2))[b] for b in BINS]
            ymax = max(ymax, max(ys))
            ls = (0, (5, 3)) if slot == 0 else "solid"
            ax.plot(range(3), ys, color=t["series"][slot], linewidth=2, linestyle=ls,
                    marker="s" if slot == 3 else "o", markersize=8 if slot == 3 else 8, markeredgecolor=t["surface"], markeredgewidth=2, solid_capstyle="round")
        ax.set_xticks(range(3), ["0–20 m", "20–40 m", "40–80 m"])
        ax.set_xlim(-0.25, 2.25)
        style(ax, t, ygrid=True)
        ax.spines["left"].set_visible(False)
        ax.set_title(ptitle, loc="left", fontsize=10, color=t["ink"], pad=8)
    axes[0].set_ylim(0, ymax * 1.12)
    axes[0].set_ylabel("car median BEV error (m)", color=t["ink2"], fontsize=10)
    fig_legend(fig, t, [(Line2D([0], [0], color=t["series"][s], linewidth=2,
                                linestyle=(0, (5, 3)) if s == 0 else "solid", marker="s" if s == 3 else "o",
                                markersize=6), lab)
                        for lab, _, _, s in series], y=0.875, ncol=4)
    fig.text(0.01, 0.97, "Camera-only car positions, before and after dense depth", ha="left", va="top",
             fontsize=13, fontweight="bold", color=t["ink"])
    fig.subplots_adjust(left=0.08, right=0.98, top=0.70, bottom=0.09, wspace=0.08)
    fig.savefig(out, facecolor=t["surface"])
    plt.close(fig)


def chart_tracking(t, trk, out):
    rows = [("bytetrack_low_0.3", "second association on low-score boxes"),
            ("image_iou_cost_w2", "image-IoU term in the association cost"),
            ("tuned_filter", "low-score stage + retuned filter (LOSO)"),
            ("depth_fusion_sgbm", "SGBM stereo depth fusion"),
            ("depth_fusion_gm_sceneflow", "GMStereo (Scene Flow) depth fusion"),
            ("tuned_depth_fusion_sgbm", "retuned filter + SGBM fusion"),
            ("tuned_depth_fusion_gm_sceneflow", "retuned filter + GMStereo fusion")]
    rows = [r for r in rows if r[0] in trk]
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(8.6, 3.9), dpi=150)
    fig.patch.set_facecolor(t["surface"])
    base = trk["baseline"]
    cls = [("car", "car_HOTA", 0, 0.14), ("pedestrian", "pedestrian_HOTA", 1, -0.14)]
    for i, (k, lab) in enumerate(rows):
        y = len(rows) - 1 - i
        for c, key, slot, dy in cls:
            g = trk[k][key] - base[key]
            lo, hi = trk[k]["hota_gain_ci95"][c]
            ax.plot([lo, hi], [y + dy, y + dy], color=t["series"][slot], linewidth=2, solid_capstyle="round")
            ax.plot([g], [y + dy], "o", color=t["series"][slot], markersize=8, markeredgecolor=t["surface"],
                    markeredgewidth=2)
        g = trk[k]["car_HOTA"] - base["car_HOTA"]
        ax.text(0.071, y, f"car {trk[k]['car_HOTA']:.3f} / ped {trk[k]['pedestrian_HOTA']:.3f}",
                va="center", fontsize=9, color=t["ink2"])
    ax.axvline(0, color=t["ink2"], linewidth=1)
    ax.set_yticks(range(len(rows)), [lab for _, lab in reversed(rows)])
    ax.set_xlim(-0.07, 0.125)
    ax.set_xticks([-0.06, -0.04, -0.02, 0, 0.02, 0.04, 0.06])
    ax.set_xlabel(f"HOTA change vs the shipped tracker (car {base['car_HOTA']:.3f}, ped "
                  f"{base['pedestrian_HOTA']:.3f})\ndot = all 11 sequences, line = 95% bootstrap interval "
                  "over sequences", color=t["ink2"], fontsize=9)
    style(ax, t, xgrid=True)
    ax.spines["left"].set_visible(False)
    fig_legend(fig, t, [(Line2D([0], [0], color=t["series"][s], linewidth=2, marker="o", markersize=6), c)
                        for c, _, s, _ in cls], y=0.875, ncol=2)
    fig.text(0.01, 0.97, "Tracking changes, one at a time (KITTI val, TensorRT FP16 detections)",
             ha="left", va="top", fontsize=13, fontweight="bold", color=t["ink"])
    fig.subplots_adjust(left=0.36, right=0.98, top=0.76, bottom=0.18)
    fig.savefig(out, facecolor=t["surface"])
    plt.close(fig)


def chart_latency(t, dep, out):
    modes = [("host", "host resize (before)"), ("device", "CUDA resize"), ("graph", "CUDA resize + graph")]
    names = {"fp16": "FP16", "int8": "INT8 implicit", "qdq_conv": "INT8 Q/DQ (Conv)"}
    items = []  # (y, label, value, slot) with a header line per GPU
    y = 0.0
    heads = []
    for tag, g in dep.items():
        heads.append((y, g["gpu"]))
        y += 0.8
        for p in ("fp16", "int8", "qdq_conv"):
            for m, lab in modes:
                v = g["latency"].get(f"{p}_{m}")
                if v and (p == "fp16" or m == "graph"):
                    items.append((y, f"{names[p]}, {lab}", v, 0 if p == "fp16" else 1))
                    y += 1
        y += 0.3
    h = 0.36 * y + 1.5
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(8.6, h), dpi=150)
    fig.patch.set_facecolor(t["surface"])
    xmax = max(v["p99_ms"] for _, _, v, _ in items) * 1.42
    for yy, lab, v, slot in items:
        ax.barh(yy, v["p50_ms"], height=0.6, color=t["series"][slot], linewidth=0)
        ax.plot([v["p50_ms"], v["p99_ms"]], [yy, yy], color=t["ink2"], linewidth=1.5)
        ax.plot([v["p99_ms"]], [yy], "|", color=t["ink2"], markersize=9, markeredgewidth=1.5)
        ax.text(v["p99_ms"] + xmax * 0.012, yy, f"{v['p50_ms']:.2f} ms  ({v['fps']:.0f} fps)", va="center",
                fontsize=9, color=t["ink"])
    ax.set_yticks([i[0] for i in items], [i[1] for i in items], fontsize=9)
    for yy, gname in heads:
        ax.text(-0.012, yy, gname, transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=10, fontweight="bold", color=t["ink"])
    ax.set_ylim(y - 0.5, -0.6)
    ax.set_xlim(0, xmax)
    ax.set_xlabel("ms per frame, bar = p50, tick = p99; KITTI 1280×384, batch 1, mean of 3 runs",
                  color=t["ink2"], fontsize=9)
    style(ax, t, xgrid=True)
    ax.spines["left"].set_visible(False)
    fig_legend(fig, t, [(plt.Rectangle((0, 0), 1, 1, color=t["series"][s]), lab)
                        for s, lab in ((0, "FP16 engine"), (1, "INT8 engine"))], y=1 - 0.5 / h, ncol=2)
    fig.text(0.01, 1 - 0.12 / h, "Detector latency: host vs device preprocessing", ha="left", va="top",
             fontsize=13, fontweight="bold", color=t["ink"])
    fig.subplots_adjust(left=0.3, right=0.98, top=1 - 0.95 / h, bottom=0.55 / h)
    fig.savefig(out, facecolor=t["surface"])
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="assets")
    ap.add_argument("--summary", default="results/improve/summary.json")
    a = ap.parse_args()
    lift, trk, dep = lifting(), tracker(), deploy()
    Path(a.summary).write_text(json.dumps({"lifting_per_box": lift, "tracking": trk, "deploy": dep},
                                          indent=2) + "\n")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for mode, t in THEMES.items():
        sfx = "" if mode == "light" else "_dark"
        chart_lift(t, lift, trk["rows"], out / f"improve_lift{sfx}.png")
        chart_tracking(t, trk["rows"], out / f"improve_tracking{sfx}.png")
        if dep:
            chart_latency(t, dep, out / f"improve_latency{sfx}.png")
    print("wrote", a.summary, "and charts to", out)


if __name__ == "__main__":
    main()
