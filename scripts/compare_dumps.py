"""Max / mean absolute difference between two bench_detector raw-output dumps (logits + boxes),
the share of images whose top-scoring query and its class agree, and a detection-level check:
RT-DETR's query order can change with tiny input differences (a different top-300 encoder
proposal set), so slot-by-slot logit differences are large even when the detections agree. The
detections above --score-thr (sigmoid of the logit) of A are matched to B's by class and
box IoU >= 0.9 (boxes cx, cy, w, h).

    python scripts/compare_dumps.py <dump dir A> <dump dir B> --queries 300 --classes 3 --out F.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _dets(logits: np.ndarray, boxes: np.ndarray, thr: float):
    sc = 1.0 / (1.0 + np.exp(-logits))
    cls = sc.argmax(1)
    s = sc.max(1)
    keep = s >= thr
    return cls[keep], s[keep], boxes[keep]


def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a1, a2 = a[:, None, :2] - a[:, None, 2:] / 2, a[:, None, :2] + a[:, None, 2:] / 2
    b1, b2 = b[None, :, :2] - b[None, :, 2:] / 2, b[None, :, :2] + b[None, :, 2:] / 2
    wh = np.clip(np.minimum(a2, b2) - np.maximum(a1, b1), 0, None)
    inter = wh[..., 0] * wh[..., 1]
    area = lambda x: x[..., 2] * x[..., 3]  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-12)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--queries", type=int, default=300)
    p.add_argument("--classes", type=int, default=3)
    p.add_argument("--score-thr", type=float, default=0.3)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    q, c = a.queries, a.classes
    dl, db, same_top, n = [], [], 0, 0
    n_a = n_b = n_match = 0
    score_diff = []
    for fa in sorted(Path(a.a).glob("*.bin")):
        if fa.name.startswith("input_"):
            continue
        x = np.fromfile(fa, np.float32)
        y = np.fromfile(Path(a.b) / fa.name, np.float32)
        lx, bx = x[: q * c].reshape(q, c), x[q * c:].reshape(q, 4)
        ly, by = y[: q * c].reshape(q, c), y[q * c:].reshape(q, 4)
        dl.append(np.abs(lx - ly).max())
        db.append(np.abs(bx - by).max())
        ca, sa, ba = _dets(lx, bx, a.score_thr)
        cb, sb, bb = _dets(ly, by, a.score_thr)
        n_a, n_b = n_a + len(ca), n_b + len(cb)
        if len(ca) and len(cb):
            m = _iou(ba, bb) * (ca[:, None] == cb[None, :])
            j = m.argmax(1)
            ok = m[np.arange(len(ca)), j] >= 0.9
            n_match += int(ok.sum())
            score_diff += list(np.abs(sa[ok] - sb[j[ok]]))
        same_top += int(np.unravel_index(lx.argmax(), lx.shape) == np.unravel_index(ly.argmax(), ly.shape))
        n += 1
    res = {"a": a.a, "b": a.b, "images": n, "max_abs_logit_diff": float(max(dl)),
           "mean_max_abs_logit_diff": float(np.mean(dl)), "max_abs_box_diff": float(max(db)),
           "top_query_agreement": same_top / n, "score_thr": a.score_thr,
           "detections_a": n_a, "detections_b": n_b,
           "detections_a_matched_in_b": n_match / max(n_a, 1),
           "matched_max_abs_score_diff": float(max(score_diff)) if score_diff else None,
           "matched_mean_abs_score_diff": float(np.mean(score_diff)) if score_diff else None}
    Path(a.out).write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res))


if __name__ == "__main__":
    main()
