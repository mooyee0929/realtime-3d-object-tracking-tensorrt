"""PyTorch -> ONNX export of the detector.

    python -m rt3d.export_onnx --model data/models/rtdetr_r18vd --out engines/rtdetr_r18vd.onnx

The graph has a static batch-1 input (real-time inference is batch 1) and opset 17, the
highest opset TensorRT 8.6's ONNX parser supports.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import onnx
import torch

from rt3d.detector import DEFAULT_MODEL, load_detector
from rt3d.preprocess import INPUT_SIZE


def export(model_dir: str | Path, out: str | Path, opset: int = 17,
           num_labels: int | None = None, weights: str | Path | None = None,
           input_size: tuple[int, int] = (INPUT_SIZE, INPUT_SIZE), batch: int = 1) -> Path:
    """Static-shape export (batch x 3 x H x W); batch > 1 is only used for profiling."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    model = load_detector(model_dir, num_labels=num_labels)
    if weights is not None:
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    w, h = input_size
    dummy = torch.rand(batch, 3, h, w)
    with torch.no_grad():
        torch.onnx.export(model, (dummy,), str(out), input_names=["images"],
                          output_names=["logits", "boxes"], opset_version=opset,
                          do_constant_folding=True, dynamo=False)
    m = onnx.load(str(out))
    onnx.checker.check_model(m)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=str(DEFAULT_MODEL))
    p.add_argument("--weights", default=None, help="state_dict from rt3d.finetune (optional)")
    p.add_argument("--num-labels", type=int, default=None)
    p.add_argument("--out", default="engines/rtdetr_r18vd.onnx")
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--input-size", type=int, nargs=2, default=(INPUT_SIZE, INPUT_SIZE),
                   metavar=("W", "H"))
    p.add_argument("--batch", type=int, default=1, help="static batch size (profiling only)")
    a = p.parse_args()
    path = export(a.model, a.out, a.opset, a.num_labels, a.weights, tuple(a.input_size), a.batch)
    print(f"wrote {path} ({path.stat().st_size / 2**20:.1f} MiB)")


if __name__ == "__main__":
    main()
