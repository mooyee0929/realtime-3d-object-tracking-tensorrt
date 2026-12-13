"""RT-DETR (Apache-2.0, PekingU/rtdetr_r18vd via Hugging Face transformers) as a plain module
with a fixed tensor interface, so that PyTorch, ONNX Runtime and TensorRT run the same graph:

    images [1, 3, 640, 640] float32 in [0, 1]
      -> logits [1, 300, C] (pre-sigmoid), boxes [1, 300, 4] (normalized cxcywh)
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

DEFAULT_MODEL = Path("data/models/rtdetr_r18vd")


class RTDetrTensorWrapper(nn.Module):
    def __init__(self, hf_model: nn.Module):
        super().__init__()
        self.model = hf_model

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.model(pixel_values=images)
        return out.logits, out.pred_boxes


def load_detector(model_dir: str | Path = DEFAULT_MODEL, num_labels: int | None = None,
                  device: str = "cpu") -> RTDetrTensorWrapper:
    from transformers import RTDetrForObjectDetection

    kwargs = {}
    if num_labels is not None:
        kwargs = {"num_labels": num_labels, "ignore_mismatched_sizes": True}
    hf = RTDetrForObjectDetection.from_pretrained(str(model_dir), **kwargs)
    return RTDetrTensorWrapper(hf).eval().to(device)
