"""Output parity between a reference backend (PyTorch FP32) and another backend, from dumps.

    python -m rt3d.parity --ref results/raw/torch_fp32 --other results/raw/trt_fp16 \
        --name trt_fp16 --out results/parity/trt_fp16.json

Reported per image and aggregated:
  * detections (score > threshold): fraction of reference detections that the other backend
    reproduces with the same class and IoU >= 0.9 (recall) and the converse (precision);
    IoU and |score difference| of the matched pairs
  * raw per-query tensor differences (informative only: query order can change)

Use lossless inputs (PNG, see data/README.md) to measure the backend alone: the C++ runtime
decodes JPEG with stb_image, Python with PIL, and the two decoders differ by a few grey levels.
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


def match_detections(ref_boxes, ref_labels, ref_scores, o_boxes, o_labels, o_scores) -> dict:
    """For every reference detection, the best same-class IoU among the other backend's
    detections and the score difference to that match."""
    n = len(ref_boxes)
    if n == 0:
        return {"best_iou": np.zeros(0), "score_abs": np.zeros(0)}
    if len(o_boxes) == 0:
        return {"best_iou": np.zeros(n), "score_abs": np.full(n, np.nan)}
    iou = box_iou(ref_boxes, o_boxes) * (ref_labels[:, None] == o_labels[None, :])
    j = iou.argmax(axis=1)
    return {"best_iou": iou[np.arange(n), j], "score_abs": np.abs(ref_scores - o_scores[j])}


def compare(ref: tuple[np.ndarray, np.ndarray], other: tuple[np.ndarray, np.ndarray],
            score_thr: float = 0.3, size: tuple[int, int] = (640, 640)) -> dict:
    """Detection-level parity. Raw per-query differences are also reported but are not a
    parity measure on their own: RT-DETR picks its 300 queries by top-k over encoder scores,
    so a tiny numeric difference can reorder queries without changing any detection."""
    (rl, rb), (ol, ob) = ref, other
    dr = postprocess(rl, rb, *size, score_threshold=score_thr)
    do = postprocess(ol, ob, *size, score_threshold=score_thr)
    fwd = match_detections(dr.boxes, dr.labels, dr.scores, do.boxes, do.labels, do.scores)
    bwd = match_detections(do.boxes, do.labels, do.scores, dr.boxes, dr.labels, dr.scores)
    ok = fwd["best_iou"] >= 0.5
    return {
        "n_ref_dets": int(len(dr.scores)), "n_other_dets": int(len(do.scores)),
        "det_recall": float((fwd["best_iou"] >= 0.9).mean()) if len(dr.scores) else 1.0,
        "det_precision": float((bwd["best_iou"] >= 0.9).mean()) if len(do.scores) else 1.0,
        "matched_iou_mean": float(fwd["best_iou"][ok].mean()) if ok.any() else float("nan"),
        "matched_iou_min": float(fwd["best_iou"].min()) if len(dr.scores) else 1.0,
        "matched_score_abs_max": float(fwd["score_abs"][ok].max()) if ok.any() else float("nan"),
        "matched_score_abs_mean": float(fwd["score_abs"][ok].mean()) if ok.any() else float("nan"),
        "raw_logit_max_abs": float(np.abs(rl - ol).max()),
        "raw_box_max_abs": float(np.abs(rb - ob).max()),
        "same_query_order_top10": bool((np.argsort(-rl.max(1))[:10] == np.argsort(-ol.max(1))[:10]).all()),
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
        v = v[~np.isnan(v)]
        agg[k] = ({"mean": float(v.mean()), "max": float(v.max()), "min": float(v.min())}
                  if v.size else None)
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
    print(f"{a.name}: det recall {agg['det_recall']['mean']:.4f}, matched IoU "
          f"{agg['matched_iou_mean']['mean']:.5f}, matched |dscore| max "
          f"{agg['matched_score_abs_max']['max']:.2e}")


if __name__ == "__main__":
    main()
