"""Explicit INT8 quantization: inserts QuantizeLinear / DequantizeLinear pairs into the ONNX
model with ONNX Runtime's static quantizer, for TensorRT's explicit-precision mode
(build_engine --precision int8-qdq).

TensorRT's implicit INT8 mode (calibrator + kINT8 flag) lets the builder pick, per layer,
whichever of FP16 / INT8 is faster; on a V100 it kept only 5 of 140 layers in INT8. With Q/DQ
nodes the quantized layers must run in INT8, so this measures what forcing INT8 costs or saves.

Scales: symmetric (zero point 0, as TensorRT requires), per-channel for weights, percentile
calibration on KITTI training frames (results/raw/kitti_lists/calib.txt), so no evaluation
frame is seen.

    python -m rt3d.quantize_qdq --onnx engines/rtdetr_r18vd_kitti.onnx \
        --out engines/rtdetr_r18vd_kitti_qdq_conv.onnx --ops Conv \
        --calib-list results/raw/kitti_lists/calib.txt --input-size 1280 384
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from rt3d.preprocess import load_rgb, preprocess


class FrameReader:
    def __init__(self, paths: list[str], name: str, size: tuple[int, int]):
        self.paths, self.name, self.size, self.i = paths, name, size, 0

    def get_next(self):
        if self.i >= len(self.paths):
            return None
        x = preprocess(load_rgb(self.paths[self.i]), self.size)
        self.i += 1
        return {self.name: x}

    def rewind(self):
        self.i = 0


def _streaming_collect(chunk: int):
    """ONNX Runtime's histogram calibrator keeps every intermediate tensor of every calibration
    frame in memory before building histograms (tens of GB for this model at 1280x384, which is
    what killed the first run). Feed the histogram collector every `chunk` frames instead; the
    collector merges histograms across calls, so the result is the same percentile calibration."""
    from onnxruntime.quantization import calibrate as cal

    def collect_data(self, data_reader):
        names = [o.name for o in self.infer_session.get_outputs()]
        done = False
        seen = 0
        while not done:
            batch = []
            while len(batch) < chunk:
                inputs = data_reader.get_next()
                if not inputs:
                    done = True
                    break
                batch.append([o.copy() for o in self.infer_session.run(None, inputs)])
            if not batch:
                break
            seen += len(batch)
            merged = {k: [b[i] for b in batch] for i, k in enumerate(names) if k in self.tensors_to_calibrate}
            if not self.collector:
                self.collector = cal.HistogramCollector(
                    method=self.method, symmetric=self.symmetric, num_bins=self.num_bins,
                    num_quantized_bins=self.num_quantized_bins, percentile=self.percentile,
                    scenario=self.scenario)
            self.collector.collect(merged)
            del batch, merged
        if seen == 0:
            raise ValueError("No data is collected.")
        self.clear_collected_data()

    cal.HistogramCalibrater.collect_data = collect_data


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--onnx", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--ops", default="Conv", help="comma list of op types to quantize")
    p.add_argument("--calib-list", required=True)
    p.add_argument("--calib-count", type=int, default=200)
    p.add_argument("--input-size", type=int, nargs=2, default=(1280, 384), metavar=("W", "H"))
    p.add_argument("--method", choices=("percentile", "minmax", "entropy"), default="percentile")
    p.add_argument("--percentile", type=float, default=99.99)
    p.add_argument("--chunk", type=int, default=4, help="calibration frames per histogram update")
    p.add_argument("--recipe", choices=("ort", "trt"), default="trt",
                   help="ort: ONNX Runtime graph optimisation before quantization, int8 weights; "
                        "trt: no ORT fusion, float weights with their own Q/DQ pair, a dedicated "
                        "Q/DQ pair per consumer (the layout TensorRT's explicit mode expects)")
    a = p.parse_args()
    _streaming_collect(a.chunk)

    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import (CalibrationMethod, QuantFormat, QuantType,
                                          quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process

    paths = [l.strip() for l in open(a.calib_list) if l.strip()][: a.calib_count]
    name = onnx.load(a.onnx, load_external_data=False).graph.input[0].name
    pre = Path(a.out).with_suffix(".pre.onnx")
    t0 = time.time()
    quant_pre_process(a.onnx, str(pre), skip_symbolic_shape=True, skip_optimization=a.recipe == "trt")
    trt = a.recipe == "trt"
    method = {"percentile": CalibrationMethod.Percentile, "minmax": CalibrationMethod.MinMax,
              "entropy": CalibrationMethod.Entropy}[a.method]
    # CPU: the onnxruntime-gpu wheel in this environment is built for CUDA 13, not the cluster's 11.8.
    providers = ["CPUExecutionProvider"]
    quantize_static(
        str(pre), a.out, FrameReader(paths, name, tuple(a.input_size)),
        quant_format=QuantFormat.QDQ, activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
        per_channel=True, op_types_to_quantize=a.ops.split(","), calibrate_method=method,
        calibration_providers=providers,
        extra_options={"ActivationSymmetric": True, "WeightSymmetric": True,
                       "CalibPercentile": a.percentile, "AddQDQPairToWeight": trt,
                       "DedicatedQDQPair": trt, "QDQKeepRemovableActivations": False,
                       # TensorRT 8.6 rejects DequantizeLinear on an INT32 bias initializer.
                       "QuantizeBias": False})
    pre.unlink(missing_ok=True)
    m = onnx.load(a.out, load_external_data=False)
    n_q = sum(1 for n in m.graph.node if n.op_type == "QuantizeLinear")
    inits = {i.name: i.data_type for i in m.graph.initializer}
    bad = [n.name for n in m.graph.node if n.op_type == "DequantizeLinear"
           and inits.get(n.input[0]) == onnx.TensorProto.INT32]
    if bad:
        raise SystemExit(f"INT32 DequantizeLinear inputs (TensorRT cannot parse): {bad[:3]}")
    meta = {"onnx": a.onnx, "out": a.out, "ops": a.ops.split(","), "method": a.method,
            "percentile": a.percentile, "calib_frames": len(paths), "quantize_nodes": n_q,
            "providers": providers, "recipe": a.recipe, "seconds": round(time.time() - t0, 1)}
    Path(a.out).with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
