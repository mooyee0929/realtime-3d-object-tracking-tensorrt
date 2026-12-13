"""Renders results/README.md from results/**/*.json (never edit the tables by hand).

    python scripts/render_tables.py
"""

from __future__ import annotations

import glob
import json
import re
from pathlib import Path

R = Path("results")


def load(pattern: str) -> dict[str, dict]:
    return {Path(f).stem: json.loads(Path(f).read_text()) for f in sorted(glob.glob(str(R / pattern)))}


def f(x, fmt="{:.2f}", none="–"):
    return none if x is None else fmt.format(x)


def deployment_rows(coco, parity, lat):
    ref_ap = coco.get("torch_fp32", {}).get("coco_bbox", {}).get("AP")
    tags = sorted({m.group(1) for k in list(lat) + list(coco)
                   for m in [re.match(r"trt_(.+)_(fp32|fp16|int8)$", k)]
                   if m and not m.group(1).startswith("kitti")})
    rows = [("PyTorch FP32 (reference)", "CPU", "torch_fp32", None, None),
             ("PyTorch FP32, HF/PIL preprocessing", "CPU", "torch_hfpre_fp32", None, None),
             ("ONNX Runtime C++ (CPU EP)", "CPU", "ort_cpu_cpp", "ort_cpu_cpp", "ort_cpu_cpp")]
    for t in tags:
        rows += [(f"PyTorch eager FP32 (Python)", t, None, None, f"torch_{t}_fp32"),
                 (f"PyTorch eager FP16 (Python)", t, None, None, f"torch_{t}_fp16"),
                 (f"ONNX Runtime CUDA EP FP32 (Python)", t, f"ort_cuda_{t}", f"ort_cuda_{t}", f"ort_cuda_{t}")]
        for p in ("fp32", "fp16", "int8"):
            k = f"trt_{t}_{p}"
            rows.append((f"TensorRT 8.6 {p.upper()} (C++)", t, k, k, k))
    out = []
    for name, platform, ck, pk, lk in rows:
        c = coco.get(ck, {}).get("coco_bbox") if ck else None
        pa = parity.get(pk, {}).get("aggregate") if pk else None
        la = lat.get(lk) if lk else None
        if c is None and pa is None and la is None:
            continue
        if la and la.get("label"):
            platform = la["label"].split(" / ")[0]
        e2e = (la or {}).get("latency_ms", {}).get("end_to_end")
        inf = (la or {}).get("latency_ms", {}).get("infer")
        mem = (la or {}).get("device_memory_mb")
        out.append("| " + " | ".join([
            name, platform,
            f(c["AP"] * 100, "{:.1f}") if c else "–",
            f((c["AP"] - ref_ap) * 100, "{:+.1f}") if c and ref_ap is not None else "–",
            f(pa["det_recall"]["mean"] * 100, "{:.2f}") if pa else "–",
            f(pa["matched_iou_mean"]["mean"], "{:.4f}") if pa and pa.get("matched_iou_mean") else "–",
            f(pa["matched_score_abs_max"]["max"], "{:.1e}") if pa and pa.get("matched_score_abs_max") else "–",
            f"{inf['p50']:.2f} / {inf['p99']:.2f}" if inf else "–",
            f"{e2e['p50']:.2f} / {e2e['p99']:.2f}" if e2e else "–",
            f(mem, "{:.0f}") if mem is not None and mem >= 0 else "–",
        ]) + " |")
    return out


def trt_profile_section() -> list[str]:
    p = R / "trt_profile/summary.json"
    if not p.exists():
        return []
    s = json.loads(p.read_text())
    out = ["### TensorRT engines by batch size and precision (trtexec)", "",
           f"{s['gpu']}, {s['tool']}, divided by the batch size; engines rebuilt by "
           "`scripts/trt_profile.sh` with the same flags as `build_engine`. *CUDA graph*: the same "
           "engine launched as one graph (launch overhead removed).", "",
           "| batch | precision | GPU ms / image | with CUDA graph | images / s |", "|---|---|---|---|---|"]
    for r in s["runs"]:
        out.append(f"| {r['batch']} | {r['precision'].upper()} | {f(r['per_image_ms'])} | "
                   f"{f(r['per_image_ms_cuda_graph'])} | "
                   f"{f(1000 / r['per_image_ms'] if r['per_image_ms'] else None, '{:.0f}')} |")
    out += ["", "Batch-1 engines, per-layer (TensorRT layer info + profile):", "",
            "| engine | layers by output precision | GPU time by precision | transformer (Myelin) share |",
            "|---|---|---|---|"]
    for prec, e in s["engines_b1"].items():
        if not e:
            continue
        lp = ", ".join(f"{k} {v}" for k, v in sorted(e["layers_by_output_precision"].items()))
        tp = ", ".join(f"{k} {100 * v:.1f}%" for k, v in sorted(e.get("time_share_by_precision", {}).items()))
        my = e.get("time_share_by_layer_type", {}).get("Myelin")
        out.append(f"| {prec.upper()} | {lp} | {tp} | {f(None if my is None else 100 * my, '{:.0f}%')} |")
    return out + [""]


TRACK_RUNS = [  # (file stem, description), rendered in this order when present
    ("oracle_clean", "ground-truth boxes"),
    ("oracle_noisy", "ground-truth boxes, 2 px edge noise, 10% dropped"),
    ("oracle_clean_lidar", "ground-truth boxes"),
    ("oracle_noisy_lidar", "ground-truth boxes, 2 px edge noise, 10% dropped"),
    ("track_torch_fp32", "fine-tuned RT-DETR, PyTorch FP32"),
    ("track_trt_fp32", "fine-tuned RT-DETR, TensorRT FP32 (C++)"),
    ("track_trt_fp16", "fine-tuned RT-DETR, TensorRT FP16 (C++)"),
    ("track_trt_int8", "fine-tuned RT-DETR, TensorRT INT8 (C++)"),
    ("track_trt_fp16_lidar", "fine-tuned RT-DETR, TensorRT FP16 (C++)"),
]
LIFT_METHODS = ["camera_ground", "camera_height_prior", "camera_fused", "lidar_64", "lidar_32",
                "lidar_16", "fusion_64", "fusion_32", "fusion_16"]


def kitti_sections() -> list[str]:
    K = R / "kitti"
    out: list[str] = []
    ft = K / "finetune_metrics.jsonl"
    if ft.exists():
        rows = [json.loads(x) for x in ft.read_text().splitlines() if x.strip()]
        evals = [r for r in rows if "val_AP" in r]
        cfg = json.loads((K / "finetune_config.json").read_text()) if (K / "finetune_config.json").exists() else {}
        out += ["## KITTI tracking: fine-tuning (M1)", "",
                f"RT-DETR R18 from the COCO checkpoint, 3 classes (Car, Pedestrian, Cyclist), "
                f"{cfg.get('train_images', '?')} training frames from the 10 AB3DMOT training sequences, "
                f"validation on {cfg.get('val_images', '?')} frames (every "
                f"{cfg.get('val_stride', '?')}th) of the 11 held-out sequences, input "
                f"{'x'.join(map(str, cfg.get('input_size', ['?'])))}. COCO-style AP on the validation "
                "frames (Van / Person_sitting / DontCare are ignore regions).", "",
                "| step | train loss | val AP | val AP50 | elapsed min |", "|---|---|---|---|---|"]
        for r in evals:
            out.append(f"| {r['step']} | {r['loss']:.3f} | {r['val_AP']:.3f} | {r['val_AP50']:.3f} | "
                       f"{r.get('elapsed_s', 0) / 60:.0f} |")
        out.append("")
    dets = load("kitti/det_*.json")
    if dets:
        out += ["### Detection on all frames of the 11 validation sequences", "",
                "COCO-style AP over Car / Pedestrian / Cyclist; per-class AP70 (car) and AP50 "
                "(pedestrian, cyclist) follow the KITTI IoU thresholds.", "",
                "| Detector | frames | AP | AP50 | car AP | car AP70 | ped AP | ped AP50 | cyclist AP | cyclist AP50 |",
                "|---|---|---|---|---|---|---|---|---|---|"]
        for k, v in dets.items():
            pc = v["per_class"]
            out.append("| " + " | ".join([v["name"], str(v["frames"]), f(v["AP"], "{:.3f}"), f(v["AP50"], "{:.3f}"),
                                          f(pc["Car"]["AP"], "{:.3f}"), f(pc["Car"]["AP70"], "{:.3f}"),
                                          f(pc["Pedestrian"]["AP"], "{:.3f}"), f(pc["Pedestrian"]["AP50"], "{:.3f}"),
                                          f(pc["Cyclist"]["AP"], "{:.3f}"), f(pc["Cyclist"]["AP50"], "{:.3f}")]) + " |")
        out.append("")
    lat = {k: v for k, v in load("latency/trt_kitti_*.json").items()}
    if lat:
        out += ["### Detector latency at KITTI resolution (C++, 1280x384)", "",
                "| Run | infer p50 / p99 ms | end-to-end p50 / p99 ms | FPS | device MB |", "|---|---|---|---|---|"]
        for k, v in lat.items():
            L = v["latency_ms"]
            out.append(f"| {v['label']} | {L['infer']['p50']:.2f} / {L['infer']['p99']:.2f} | "
                       f"{L['end_to_end']['p50']:.2f} / {L['end_to_end']['p99']:.2f} | "
                       f"{v['throughput_fps']:.0f} | {f(v.get('device_memory_mb'), '{:.0f}')} |")
        out.append("")
    lift = K / "lift_val.json"
    if lift.exists():
        d = json.loads(lift.read_text())
        params = (K / "lidar_params.txt").read_text().strip() if (K / "lidar_params.txt").exists() else ""
        out += ["## KITTI 3-D lifting: camera vs LiDAR (M3b)", "",
                f"Ground-truth 2-D boxes (height >= 25 px) on the validation sequences ({d['scans']} "
                "frames), BEV distance to the labelled 3-D centre. *lidar_N*: Velodyne points inside the "
                f"box, N beams (32 / 16 keep every 2nd / 4th approximate HDL-64 ring), at least "
                f"{d['min_points']} clustered points, else no estimate; *fusion_N*: LiDAR when available and consistent "
                "with the camera height prior (late-fusion check, below), else the camera height prior. *lidar64_<cluster>_<centre model>*: the four LiDAR designs "
                "(cluster behind the near quantile or the densest range window; fixed centre offset or "
                "car-extent model), each calibrated on the training sequences; lidar_N / fusion_N use the "
                "one with the lowest mean error there. LiDAR centre offset and noise fitted on the training "
                f"sequences only ({params.split(': ', 1)[-1] or 'defaults'}). NEES: mean squared "
                "Mahalanobis error of the reported covariance (2 if calibrated). Projection of a "
                f"64-beam scan: {f(d.get('projection_ms_64'))} ms; median Velodyne points inside a car "
                f"box: " + ", ".join(f"{b} beams {f(n, '{:.0f}')}" for b, n in
                                    d.get("car_points_in_box_median", {}).items()) + ".", "",
                "| Method | car coverage | car median / p90 m | car NEES | car median 0-20 / 20-40 / 40-80 m "
                "| ped coverage | ped median / p90 m | cyclist median m |",
                "|---|---|---|---|---|---|---|---|"]
        for m in LIFT_METHODS + sorted(k for k in d["methods"] if k.startswith("lidar64_")):
            if m not in d["methods"]:
                continue
            r = d["methods"][m]
            c, pd, cy = r.get("car", {}), r.get("pedestrian", {}), r.get("cyclist", {})
            bins = " / ".join(f(r.get(f"car_{b}", {}).get("median_err_m")) for b in ("0-20m", "20-40m", "40-80m"))
            out.append("| " + " | ".join([
                m, f(c.get("coverage"), "{:.3f}"), f"{f(c.get('median_err_m'))} / {f(c.get('p90_err_m'))}",
                f(c.get("mean_nees"), "{:.1f}"), bins, f(pd.get("coverage"), "{:.3f}"),
                f"{f(pd.get('median_err_m'))} / {f(pd.get('p90_err_m'))}", f(cy.get("median_err_m"))]) + " |")
        out.append("")
    sel = K / "lidar_fusion_selection.json"
    if sel.exists():
        d = json.loads(sel.read_text())
        out += ["### Late-fusion parameters (chosen on the training sequences)", "",
                "TrackEval on the 10 training sequences with ground-truth boxes, cv_fusion: LiDAR noise scale "
                "(x the robust spread fitted on the training sequences) and consistency check (LiDAR used "
                "only within max(1 m, check x range) of the camera height-prior estimate; 0 = no check). "
                "The run with the best mean of car and pedestrian HOTA is used on the validation sequences.", "",
                "| noise scale | check | car HOTA | ped HOTA | LiDAR % | |", "|---|---|---|---|---|---|"]
        for r in d["runs"]:
            chosen = "chosen" if r == d["chosen"] else ""
            out.append(f"| {r['std_scale']:g} | {r['check_rel']:g} | {r['car_HOTA']:.3f} | {r['ped_HOTA']:.3f} | "
                       f"{f(None if r['lidar_fraction'] is None else 100 * r['lidar_fraction'], '{:.0f}')} | {chosen} |")
        out.append("")
    runs = [(k, desc, json.loads((K / f"{k}.json").read_text())) for k, desc in TRACK_RUNS
            if (K / f"{k}.json").exists()]
    if runs:
        out += ["## KITTI tracking: TrackEval on the 11 validation sequences", "",
                "TrackEval Kitti2DBox (HOTA, CLEAR, Identity) on the AB3DMOT validation split; the tracker "
                "runs in BEV and reports the associated detection's 2-D box. Default tracker: constant "
                "velocity EKF, Mahalanobis gating, ground-plane lifting, ego-motion compensation from OXTS, "
                "min_hits 2. *LiDAR %*: share of tracked boxes lifted from LiDAR.", "",
                "| Detections | Variant | car HOTA | car DetA | car AssA | car MOTA | car IDF1 | car IDSW "
                "| ped HOTA | ped MOTA | ped IDF1 | LiDAR % |",
                "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for k, desc, d in runs:
            for v in d["variants"]:
                c, p_ = v.get("car", {}), v.get("pedestrian", {})
                u = v.get("lidar_usage") or {}
                out.append("| " + " | ".join([
                    desc, v["name"], f(c.get("HOTA"), "{:.3f}"), f(c.get("DetA"), "{:.3f}"),
                    f(c.get("AssA"), "{:.3f}"), f(c.get("MOTA"), "{:.3f}"), f(c.get("IDF1"), "{:.3f}"),
                    f(c.get("IDSW"), "{:.0f}"), f(p_.get("HOTA"), "{:.3f}"), f(p_.get("MOTA"), "{:.3f}"),
                    f(p_.get("IDF1"), "{:.3f}"),
                    f(None if u.get("lidar_fraction") is None else 100 * u["lidar_fraction"], "{:.0f}")]) + " |")
        out.append("")
    return out


def main() -> None:
    coco, parity, lat = load("coco/*.json"), load("parity/*.json"), load("latency/*.json")
    n_img = next(iter(coco.values()), {}).get("images", "?")
    lines = ["# Results", "", "Generated by `scripts/render_tables.py` from `results/**/*.json`; "
             "reproduce with `make bench`.", ""]
    if coco or lat:
        lines += ["## Detector deployment (RT-DETR R18, COCO-pretrained, 640x640, batch 1)", "",
                  f"Accuracy: COCO box AP on the first {n_img} images of val2017 (sorted by id). "
                  "Parity: against PyTorch FP32 on lossless PNG copies of the first "
                  "100 images (identical input pixels for every backend); *det recall* = share of "
                  "PyTorch detections (score > 0.3) reproduced with the same class at IoU >= 0.9; "
                  "*matched IoU* / *max abs Δscore* over the matched pairs. "
                  "Latency: *infer* = host tensor in -> host outputs out; *end-to-end* adds the C++ "
                  "preprocessing (decoded image -> tensor) and post-processing. Memory: device memory "
                  "allocated by the engine/runtime (TensorRT: cudaMemGetInfo delta) or peak PyTorch "
                  "allocation.", "",
                  "| Backend | Platform | AP | ΔAP | det recall % | matched IoU | max abs Δscore "
                  "| infer p50 / p99 ms | end-to-end p50 / p99 ms | device MB |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        lines += deployment_rows(coco, parity, lat)
        lines.append("")
        cpp = [(k, v) for k, v in parity.items() if "cpp_preprocess_vs_python" in v]
        if cpp:
            k, v = cpp[0]
            ip = v["cpp_preprocess_vs_python"]
            lines += [f"C++ vs Python preprocessing on {ip['image']}: max |Δ| {ip['max_abs']:.2e}, "
                      f"mean |Δ| {ip['mean_abs']:.2e} (inputs in [0, 1]).", ""]
        stage_rows = []
        for k, v in sorted(lat.items()):
            L = v.get("latency_ms", {})
            if "end_to_end" in L:
                stage_rows.append("| " + " | ".join([v["label"]] + [
                    f"{L[s]['p50']:.2f}" for s in ("preprocess", "h2d", "compute", "d2h", "postprocess", "end_to_end")]
                    + [f"{v['throughput_fps']:.0f}"]) + " |")
        if stage_rows:
            lines += ["### Latency budget per stage (C++, p50 ms)", "",
                      "| Run | preprocess | H2D | compute | D2H | postprocess | end-to-end | FPS |",
                      "|---|---|---|---|---|---|---|---|"] + stage_rows + [""]
    lines += trt_profile_section()
    sim = R / "tracking_sim.json"
    if sim.exists():
        s = json.loads(sim.read_text())
        b = s["base_config"]
        lines += ["## Tracking on simulated scenes (exact ground truth)", "",
                  f"{s['seeds']} seeds x {s['frames_per_seed']} frames at {1 / s['dt']:.0f} Hz; KITTI camera "
                  f"intrinsics and height; ego at {b['ego_speed']} m/s with sinusoidal steering; "
                  f"{b['n_cars']} cars + {b['n_pedestrians']} pedestrians; box-edge noise "
                  f"{b['pixel_std']} px, {b['p_miss'] * 100:.0f}% random misses, objects more than "
                  f"{b['occlusion_threshold'] * 100:.0f}% occluded are not detected, "
                  f"{b['fp_rate']} false positives per frame, range {b['max_range']} m. Matching: "
                  f"{s['match_threshold_m']} m in BEV. Location error: mean metres, by range "
                  "bucket 0-20 / 20-40 / 40-60 m (detections: every lifted true detection; tracks: "
                  "CLEAR-matched only).", "",
                  "| Variant | MOTA | IDF1 | ID sw. | FP | FN | MT / ML (of GT tracks) | det. error m | track error m | step µs |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for v in s["variants"]:
            lines.append("| " + " | ".join([
                v["name"], f"{v['mota']:.3f}", f"{v['idf1']:.3f}", f"{v['id_switches']:.1f}",
                f"{v['fp']:.0f}", f"{v['fn']:.0f}",
                f"{v['mostly_tracked']:.1f} / {v['mostly_lost']:.1f} ({v['gt_tracks']:.0f})",
                " / ".join(f"{e:.2f}" for e in v["detection_error_m"]),
                " / ".join(f"{e:.2f}" for e in v["track_error_m"]),
                f"{v['tracker_step_us']:.0f}"]) + " |")
        lines.append("")
    lines += kitti_sections()
    (R / "README.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {R / 'README.md'}")


if __name__ == "__main__":
    main()
