"""COCO-style 2-D detection AP on KITTI tracking sequences from KITTI-format detection files.

    python -m rt3d.kitti_det_eval --dets dets/trt_fp16 --name trt_fp16 --out results/kitti/det_trt_fp16.json

Ground truth: label_02 boxes of Car / Pedestrian / Cyclist. Van counts as an ignore region for
Car, Person_sitting for Pedestrian, and DontCare for every class (pycocotools `iscrowd`
regions), following the spirit of the KITTI benchmark; this is not the official KITTI AP with
difficulty levels, and it is computed on every frame of the evaluated sequences.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path

from rt3d.kitti import (TRACKING_VAL_SEQS, kitti_root, parse_tracking_labels, sequence_length,
                        tracking_training_dir)
from rt3d.labels import KITTI_CLASSES

IGNORE_AS = {"Van": ["Car"], "Person_sitting": ["Pedestrian"], "DontCare": list(KITTI_CLASSES)}


def evaluate(training: Path, seqs: list[str], det_dir: Path) -> dict:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    cat = {c: k + 1 for k, c in enumerate(KITTI_CLASSES)}
    images, anns, dets = [], [], []
    for s in seqs:
        n = sequence_length(training, s)
        base = len(images)
        images += [{"id": base + f, "width": 1242, "height": 375} for f in range(n)]
        for o in parse_tracking_labels(training / "label_02" / f"{s}.txt"):
            x1, y1, x2, y2 = o.bbox
            box = [x1, y1, x2 - x1, y2 - y1]
            targets = [(o.type, 0)] if o.type in cat else [(c, 1) for c in IGNORE_AS.get(o.type, [])]
            for c, crowd in targets:
                anns.append({"id": len(anns) + 1, "image_id": base + o.frame, "category_id": cat[c],
                             "bbox": box, "area": box[2] * box[3], "iscrowd": crowd})
        f = det_dir / f"{s}.txt"
        for line in (f.read_text().splitlines() if f.exists() else []):
            v = line.split()
            if len(v) < 10 or v[2] not in cat:
                continue
            x1, y1, x2, y2 = map(float, v[6:10])
            dets.append({"image_id": base + int(v[0]), "category_id": cat[v[2]],
                         "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(v[-1])})
    gt = COCO()
    gt.dataset = {"images": images, "annotations": anns,
                  "categories": [{"id": i, "name": c} for c, i in cat.items()]}
    with contextlib.redirect_stdout(io.StringIO()):
        gt.createIndex()
        ev = COCOeval(gt, gt.loadRes(dets), "bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
        per_class = {}
        for c, i in cat.items():
            e = COCOeval(gt, gt.loadRes(dets), "bbox")
            e.params.catIds = [i]
            e.evaluate()
            e.accumulate()
            e.summarize()
            per_class[c] = {"AP": float(e.stats[0]), "AP50": float(e.stats[1]), "AP70": None}
            # AP at IoU 0.7 (the KITTI car threshold) from the precision array.
            import numpy as np

            prec = e.eval["precision"][list(np.round(e.params.iouThrs, 2)).index(0.7), :, 0, 0, -1]
            per_class[c]["AP70"] = float(prec[prec > -1].mean()) if (prec > -1).any() else 0.0
    return {"AP": float(ev.stats[0]), "AP50": float(ev.stats[1]), "AP75": float(ev.stats[2]),
            "per_class": per_class, "frames": len(images), "detections": len(dets)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kitti-root", default=None)
    p.add_argument("--seqs", default=",".join(TRACKING_VAL_SEQS))
    p.add_argument("--dets", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    training = tracking_training_dir(kitti_root(a.kitti_root))
    seqs = a.seqs.split(",")
    r = evaluate(training, seqs, Path(a.dets))
    res = {"name": a.name, "dets": a.dets, "sequences": seqs, **r}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2) + "\n")
    pc = r["per_class"]
    print(f"{a.name}: AP {r['AP']:.4f} AP50 {r['AP50']:.4f} | car AP70 {pc['Car']['AP70']:.4f} "
          f"ped AP50 {pc['Pedestrian']['AP50']:.4f}")


if __name__ == "__main__":
    main()
