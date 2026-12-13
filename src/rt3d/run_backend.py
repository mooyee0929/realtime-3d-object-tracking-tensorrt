"""Run a Python-side backend over an image list and write raw output dumps.

    python -m rt3d.run_backend --backend torch --dump-dir results/raw/torch_fp32
    python -m rt3d.run_backend --backend ort-cuda --onnx engines/rtdetr_r18vd.onnx \
        --dump-dir results/raw/ort_cuda

Backends:
  torch        PyTorch FP32 (the reference), our preprocessing
  torch-hfpre  PyTorch FP32 with the Hugging Face image processor (PIL resize) instead, to
               measure what the C++-friendly preprocessing costs in accuracy
  ort-cpu      ONNX Runtime CPU execution provider
  ort-cuda     ONNX Runtime CUDA execution provider
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from rt3d.dumps import read_list, write_dump
from rt3d.preprocess import load_rgb, preprocess


def make_runner(backend: str, model_dir: str, onnx_path: str | None):
    if backend.startswith("torch"):
        import torch

        from rt3d.detector import load_detector

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        model = load_detector(model_dir, device=dev)
        hf_proc = None
        if backend == "torch-hfpre":
            from transformers import RTDetrImageProcessor

            hf_proc = RTDetrImageProcessor.from_pretrained(model_dir)

        def run(img: np.ndarray):
            if hf_proc is not None:
                x = hf_proc(images=img, return_tensors="pt")["pixel_values"]
            else:
                x = torch.from_numpy(preprocess(img))
            with torch.no_grad():
                lg, bx = model(x.to(dev))
            return lg[0].float().cpu().numpy(), bx[0].float().cpu().numpy()

        return run
    if backend in ("ort-cpu", "ort-cuda"):
        import onnxruntime as ort

        if backend == "ort-cuda" and hasattr(ort, "preload_dlls"):
            ort.preload_dlls()  # CUDA / cuDNN from the pip nvidia-* wheels
        if onnx_path is None:
            raise SystemExit("--onnx is required for ONNX Runtime backends")
        providers = (["CUDAExecutionProvider", "CPUExecutionProvider"] if backend == "ort-cuda"
                     else ["CPUExecutionProvider"])
        sess = ort.InferenceSession(onnx_path, providers=providers)
        if backend == "ort-cuda" and "CUDAExecutionProvider" not in sess.get_providers():
            raise SystemExit("CUDA execution provider unavailable")

        def run(img: np.ndarray):
            lg, bx = sess.run(["logits", "boxes"], {"images": preprocess(img)})
            return lg[0], bx[0]

        return run
    raise SystemExit(f"unknown backend {backend}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backend", required=True)
    p.add_argument("--model", default="data/models/rtdetr_r18vd")
    p.add_argument("--onnx", default=None)
    p.add_argument("--list", default="data/coco/eval_files.txt")
    p.add_argument("--image-dir", default="data/coco/val2017")
    p.add_argument("--dump-dir", required=True)
    p.add_argument("--max-images", type=int, default=None)
    a = p.parse_args()
    run = make_runner(a.backend, a.model, a.onnx)
    out = Path(a.dump_dir)
    out.mkdir(parents=True, exist_ok=True)
    names = read_list(a.list, a.max_images)
    t0 = time.time()
    for n in names:
        lg, bx = run(load_rgb(Path(a.image_dir) / n))
        write_dump(out / (Path(n).stem + ".bin"), lg, bx)
    print(f"{a.backend}: {len(names)} images -> {out} in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
