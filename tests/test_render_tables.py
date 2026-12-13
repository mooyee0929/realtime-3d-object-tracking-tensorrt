import json
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/render_tables.py"


def test_renders_from_json(tmp_path):
    r = tmp_path / "results"
    for d in ("coco", "parity", "latency"):
        (r / d).mkdir(parents=True)
    (r / "coco/torch_fp32.json").write_text(json.dumps({"images": 500, "coco_bbox": {"AP": 0.40}}))
    (r / "coco/trt_v100_fp16.json").write_text(json.dumps({"images": 500, "coco_bbox": {"AP": 0.395}}))
    agg = {k: {"mean": 0.5, "max": 1e-3, "min": 0.0}
           for k in ("matched_iou_mean", "matched_score_abs_max", "det_recall")}
    (r / "parity/trt_v100_fp16.json").write_text(json.dumps({"aggregate": agg}))
    st = {"mean": 2.0, "p50": 2.0, "p90": 2.5, "p99": 3.0, "min": 1.0, "max": 4.0}
    (r / "latency/trt_v100_fp16.json").write_text(json.dumps({
        "label": "Tesla V100 / TensorRT 8.6 FP16", "throughput_fps": 400.0, "device_memory_mb": 120.0,
        "latency_ms": {k: st for k in ("preprocess", "infer", "h2d", "compute", "d2h", "postprocess",
                                        "end_to_end")}}))
    subprocess.run([sys.executable, str(SCRIPT)], cwd=tmp_path, check=True, capture_output=True)
    md = (r / "README.md").read_text()
    assert "| TensorRT 8.6 FP16 (C++) | Tesla V100 | 39.5 | -0.5 |" in md
    assert "| PyTorch FP32 (reference) | CPU | 40.0 | +0.0 |" in md
    assert "2.00 / 3.00" in md


def test_renders_kitti_sections(tmp_path):
    k = tmp_path / "results/kitti"
    k.mkdir(parents=True)
    stat = {"n_gt": 10, "n_lifted": 9, "coverage": 0.9, "median_err_m": 0.31, "p90_err_m": 1.2,
            "mean_err_m": 0.5, "along_bias_m": 0.0, "along_std_m": 0.4, "across_std_m": 0.2, "mean_nees": 2.1}
    (k / "lift_val.json").write_text(json.dumps({
        "scans": 100, "min_points": 5, "projection_ms_64": 3.0, "car_points_in_box_median": {"64": 120.0},
        "methods": {"lidar_64": {"car": stat, "pedestrian": stat, "car_0-20m": stat}}}))
    (k / "lidar_params.txt").write_text("LiDAR parameters from the training split: --lidar-offset-car 1.2")
    metric = {"HOTA": 0.8, "DetA": 0.8, "AssA": 0.8, "MOTA": 0.9, "IDF1": 0.85, "IDSW": 12}
    (k / "oracle_clean_lidar.json").write_text(json.dumps({"variants": [
        {"name": "cv_fusion", "car": metric, "pedestrian": metric,
         "lidar_usage": {"boxes_lidar": 3, "boxes_camera": 1, "lidar_fraction": 0.75}}]}))
    subprocess.run([sys.executable, str(SCRIPT)], cwd=tmp_path, check=True, capture_output=True)
    md = (tmp_path / "results/README.md").read_text()
    assert "| lidar_64 | 0.900 | 0.31 / 1.20 | 2.1 | 0.31 / – / – | 0.900 |" in md
    assert "--lidar-offset-car 1.2" in md
    assert "| ground-truth boxes | cv_fusion | 0.800 |" in md and "| 75 |" in md
