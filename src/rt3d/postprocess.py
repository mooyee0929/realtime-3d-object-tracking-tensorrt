"""RT-DETR post-processing, identical to cpp/src/postprocess.cpp."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Detections:
    boxes: np.ndarray  # N x 4 xyxy pixels
    scores: np.ndarray  # N
    labels: np.ndarray  # N (detector class index)


def postprocess(logits: np.ndarray, boxes: np.ndarray, image_w: int, image_h: int,
                top_k: int = 300, score_threshold: float = 0.0) -> Detections:
    """logits: Q x C, boxes: Q x 4 normalized cxcywh. Top-k over sigmoid(Q x C), then threshold."""
    logits = np.asarray(logits, dtype=np.float32).reshape(-1, logits.shape[-1])
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    num_classes = logits.shape[1]
    flat = logits.reshape(-1)
    k = min(top_k, flat.size)
    # Stable descending order: ties broken by lower flat index, as in the C++ code.
    order = np.lexsort((np.arange(flat.size), -flat))[:k]
    scores = 1.0 / (1.0 + np.exp(-flat[order].astype(np.float64)))
    keep = scores > score_threshold
    order, scores = order[keep], scores[keep]
    q, c = order // num_classes, order % num_classes
    b = boxes[q]
    cx, cy, w, h = b[:, 0] * image_w, b[:, 1] * image_h, b[:, 2] * image_w, b[:, 3] * image_h
    xyxy = np.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], axis=1)
    return Detections(xyxy.astype(np.float32), scores.astype(np.float32), c.astype(np.int64))


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU of N x 4 and M x 4 xyxy boxes."""
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(axis=2)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)
