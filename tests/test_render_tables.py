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
