"""Output parity between a reference backend (PyTorch FP32) and another backend, from dumps.

    python -m rt3d.parity --ref results/raw/torch_fp32 --other results/raw/trt_fp16 \
        --name trt_fp16 --out results/parity/trt_fp16.json

Reported per image and aggregated:
  * raw tensors: max / mean |delta| of logits, sigmoid scores and boxes
  * detections (score > threshold): fraction of reference detections that the other backend
    reproduces with the same class and IoU >= 0.9 (recall) and the converse (precision)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from rt3d.dumps import read_dump, read_list
from rt3d.postprocess import box_iou, postprocess


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x.astype(np.float64)))


def match_fraction(a_boxes, a_labels, b_boxes, b_labels, iou_thr: float = 0.9) -> float:
    """Fraction of detections in a with a same-class detection in b at IoU >= iou_thr."""
    if len(a_boxes) == 0:
        return 1.0
    if len(b_boxes) == 0:
        return 0.0
    iou = box_iou(a_boxes, b_boxes)
    same = a_labels[:, None] == b_labels[None, :]
    return float(((iou >= iou_thr) & same).any(axis=1).mean())


def compare(ref: tuple[np.ndarray, np.ndarray], other: tuple[np.ndarray, np.ndarray],
            score_thr: float = 0.3, size: tuple[int, int] = (640, 640)) -> dict:
    (rl, rb), (ol, ob) = ref, other
    d_logit = np.abs(rl - ol)
    d_score = np.abs(sigmoid(rl) - sigmoid(ol))
    d_box = np.abs(rb - ob)
    dr = postprocess(rl, rb, *size, score_threshold=score_thr)
    do = postprocess(ol, ob, *size, score_threshold=score_thr)
    return {
        "logit_max_abs": float(d_logit.max()), "logit_mean_abs": float(d_logit.mean()),
        "score_max_abs": float(d_score.max()),
        "box_max_abs": float(d_box.max()), "box_mean_abs": float(d_box.mean()),
        "n_ref_dets": int(len(dr.scores)), "n_other_dets": int(len(do.scores)),
        "det_recall": match_fraction(dr.boxes, dr.labels, do.boxes, do.labels),
        "det_precision": match_fraction(do.boxes, do.labels, dr.boxes, dr.labels),
    }


def compare_dirs(ref_dir: str | Path, other_dir: str | Path, names: list[str],
                 score_thr: float = 0.3) -> dict:
    per = []
    for n in names:
        stem = Path(n).stem
        per.append(compare(read_dump(Path(ref_dir) / f"{stem}.bin"),
                           read_dump(Path(other_dir) / f"{stem}.bin"), score_thr))
    agg = {}
    for k in per[0]:
        v = np.array([p[k] for p in per], dtype=np.float64)
        agg[k] = {"mean": float(v.mean()), "max": float(v.max()), "min": float(v.min())}
    return {"images": len(per), "score_threshold": score_thr, "aggregate": agg}


def input_parity(dump_dir: str | Path, image_dir: str | Path, names: list[str]) -> dict | None:
    """Compares the C++ preprocessed tensor (input_<stem>.bin) with the Python one."""
    from rt3d.preprocess import load_rgb, preprocess

    for n in names:
        f = Path(dump_dir) / f"input_{Path(n).stem}.bin"
        if f.exists():
            cpp = np.fromfile(f, dtype=np.float32)
            py = preprocess(load_rgb(Path(image_dir) / n)).ravel()
            d = np.abs(cpp - py)
            return {"image": n, "max_abs": float(d.max()), "mean_abs": float(d.mean())}
    return None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ref", required=True)
    p.add_argument("--other", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--list", default="data/coco/eval_files.txt")
    p.add_argument("--image-dir", default="data/coco/val2017")
    p.add_argument("--max-images", type=int, default=None)
    p.add_argument("--score-thr", type=float, default=0.3)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    names = read_list(a.list, a.max_images)
    res = {"name": a.name, "reference": a.ref, "other": a.other,
           **compare_dirs(a.ref, a.other, names, a.score_thr)}
    ip = input_parity(a.other, a.image_dir, names)
    if ip is not None:
        res["cpp_preprocess_vs_python"] = ip
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2) + "\n")
    agg = res["aggregate"]
    print(f"{a.name}: box max {agg['box_max_abs']['max']:.2e}, score max "
          f"{agg['score_max_abs']['max']:.2e}, det recall {agg['det_recall']['mean']:.4f}")


if __name__ == "__main__":
    main()
