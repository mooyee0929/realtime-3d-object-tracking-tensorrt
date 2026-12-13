import json
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/trt_profile_summary.py"


def log(median: float, qps: float) -> str:
    # Line format of trtexec 8.6 performance summaries.
    return (f"[12/13/2026-02:00:00] [I] Throughput: {qps} qps\n"
            f"[12/13/2026-02:00:00] [I] GPU Compute Time: min = 1.0 ms, max = 9.0 ms, mean = {median + 0.1} ms, "
            f"median = {median} ms, percentile(90%) = 4.0 ms, percentile(95%) = 4.5 ms, percentile(99%) = 5.0 ms\n")


def test_summary(tmp_path):
    (tmp_path / "trtexec_b1_fp16.build.log").write_text(log(3.6, 270.0))
    (tmp_path / "trtexec_b1_fp16.graph.log").write_text(log(2.0, 480.0))
    (tmp_path / "trtexec_b4_fp16.build.log").write_text(log(8.0, 120.0))
    layers = {"Layers": [
        {"Name": "conv1", "LayerType": "CaskConvolution",
         "Outputs": [{"Format/Datatype": "Channel major FP16 format where channel % 8 == 0"}]},
        {"Name": "{ForeignNode[attn]}", "LayerType": "Myelin",
         "Outputs": [{"Format/Datatype": "Row major linear FP32"}]},
        {"Name": "topk", "LayerType": "TopK", "Outputs": [{"Format/Datatype": "Row major linear Int32"}]}]}
    (tmp_path / "layers_b1_fp16.json").write_text(json.dumps(layers))
    prof = [{"count": 500}, {"name": "conv1", "timeMs": 500, "averageMs": 1.0, "medianMs": 1.0, "percentage": 25},
            {"name": "{ForeignNode[attn]}", "timeMs": 1500, "averageMs": 3.0, "medianMs": 3.0, "percentage": 75}]
    (tmp_path / "profile_b1_fp16.json").write_text(json.dumps(prof))
    subprocess.run([sys.executable, str(SCRIPT), "--dir", str(tmp_path)], check=True, capture_output=True)
    s = json.loads((tmp_path / "summary.json").read_text())
    r = {(x["batch"], x["precision"]): x for x in s["runs"]}
    assert r[(1, "fp16")]["per_image_ms"] == 3.6
    assert r[(1, "fp16")]["per_image_ms_cuda_graph"] == 2.0
    assert r[(4, "fp16")]["per_image_ms"] == 2.0 and r[(4, "fp16")]["cuda_graph"] is None
    e = s["engines_b1"]["fp16"]
    assert e["layers_by_output_precision"] == {"fp16": 1, "fp32": 1, "int": 1}
    assert e["time_share_by_precision"] == {"fp16": 0.25, "fp32": 0.75}
    assert e["slowest_layers"][0]["type"] == "Myelin"
    assert s["engines_b1"]["fp32"] is None
