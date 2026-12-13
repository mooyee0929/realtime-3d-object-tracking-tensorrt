"""Python-side GPU latency baselines for the deployment table (network only, batch 1):
PyTorch eager FP32 / FP16 and ONNX Runtime with the CUDA execution provider.

    python scripts/bench_python_gpu.py --onnx engines/rtdetr_r18vd.onnx --tag tesla_v100 \
        --gpu-name "Tesla V100"

Each run writes results/latency/<backend>_<tag>.json in the same schema as bench_detector
(only `infer` is filled: host input -> host outputs, including copies and synchronization).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


def stats(ms: list[float]) -> dict:
    a = np.sort(np.asarray(ms))
    return {"mean": float(a.mean()), "p50": float(np.percentile(a, 50)), "p90": float(np.percentile(a, 90)),
            "p99": float(np.percentile(a, 99)), "min": float(a[0]), "max": float(a[-1])}


def write(path: Path, label: str, backend: str, ms: list[float], mem_mb: float, warmup: int) -> None:
    s = stats(ms)
    path.write_text(json.dumps({"label": label, "backend": backend, "input": [640, 640],
                                "warmup": warmup, "iters": len(ms), "latency_ms": {"infer": s},
                                "throughput_fps": 1000.0 / s["mean"], "device_memory_mb": mem_mb},
                               indent=2) + "\n")
    print(f"{label}: p50 {s['p50']:.2f} ms, p99 {s['p99']:.2f} ms")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--onnx", required=True)
    p.add_argument("--model", default="data/models/rtdetr_r18vd")
    p.add_argument("--tag", required=True)
    p.add_argument("--gpu-name", default="GPU")
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--iters", type=int, default=500)
    p.add_argument("--skip-ort", action="store_true", help="PyTorch only (ORT CUDA: scripts/ort_cuda.sh)")
    p.add_argument("--skip-torch", action="store_true",
                   help="ONNX Runtime only (for an environment without torch, e.g. a CUDA 12 ORT venv)")
    a = p.parse_args()
    out = Path("results/latency")
    out.mkdir(parents=True, exist_ok=True)
    x = np.random.default_rng(0).random((1, 3, 640, 640), dtype=np.float32)

    for prec in () if a.skip_torch else ("fp32", "fp16"):
        import torch

        from rt3d.detector import load_detector

        torch.backends.cudnn.benchmark = True
        model = load_detector(a.model, device="cuda")
        if prec == "fp16":
            model = model.half()
        torch.cuda.reset_peak_memory_stats()
        ms = []
        with torch.no_grad():
            for it in range(a.warmup + a.iters):
                t0 = time.perf_counter()
                xt = torch.from_numpy(x).cuda()
                lg, bx = model(xt.half() if prec == "fp16" else xt)
                lg.float().cpu(), bx.float().cpu()
                torch.cuda.synchronize()
                if it >= a.warmup:
                    ms.append((time.perf_counter() - t0) * 1e3)
        write(out / f"torch_{a.tag}_{prec}.json", f"{a.gpu_name} / PyTorch eager {prec.upper()}",
              f"pytorch-{prec}", ms, torch.cuda.max_memory_allocated() / 2**20, a.warmup)
        del model
        torch.cuda.empty_cache()

    if a.skip_ort:
        return
    import onnxruntime as ort

    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
    sess = ort.InferenceSession(a.onnx, providers=["CUDAExecutionProvider"])
    if "CUDAExecutionProvider" not in sess.get_providers():
        raise SystemExit("ONNX Runtime CUDA EP unavailable")
    ms = []
    for it in range(a.warmup + a.iters):
        t0 = time.perf_counter()
        sess.run(["logits", "boxes"], {"images": x})
        if it >= a.warmup:
            ms.append((time.perf_counter() - t0) * 1e3)
    write(out / f"ort_cuda_{a.tag}.json", f"{a.gpu_name} / ONNX Runtime {ort.__version__} CUDA EP FP32",
          "onnxruntime-cuda",
          ms, -1.0, a.warmup)


if __name__ == "__main__":
    main()
