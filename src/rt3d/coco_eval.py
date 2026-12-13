"""COCO box mAP of a backend's raw output dumps on a list of val2017 images.

    python -m rt3d.coco_eval --dump-dir results/raw/trt_int8 --name trt_int8 \
        --out results/coco/trt_int8.json
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path

from rt3d.dumps import read_dump, read_list
from rt3d.postprocess import postprocess

STAT_NAMES = ["AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large",
              "AR1", "AR10", "AR100", "AR_small", "AR_medium", "AR_large"]


# Names that differ between the checkpoint's id2label (VOC-style) and COCO's categories.
NAME_ALIASES = {"motorbike": "motorcycle", "aeroplane": "airplane", "sofa": "couch",
                "pottedplant": "potted plant", "diningtable": "dining table", "tvmonitor": "tv"}


def coco_category_map(categories: list[dict], id2label: dict[int, str]) -> dict[int, int]:
    """Detector index i -> COCO category id. The 80 contiguous indices follow the sorted COCO
    category ids; names are checked (with aliases) so a reordered label map fails loudly."""
    cats = sorted(categories, key=lambda c: c["id"])
    if len(cats) != len(id2label):
        raise ValueError(f"{len(id2label)} detector classes vs {len(cats)} COCO categories")
    mapping = {}
    for i in range(len(cats)):
        name = NAME_ALIASES.get(id2label[i], id2label[i])
        if name != cats[i]["name"]:
            raise ValueError(f"class {i}: detector '{id2label[i]}' vs COCO '{cats[i]['name']}'")
        mapping[i] = cats[i]["id"]
    return mapping


def evaluate(dump_dir: str | Path, names: list[str], ann_file: str | Path,
             id2label: dict[int, str]) -> dict:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(ann_file))
    by_file = {im["file_name"]: im for im in gt.dataset["images"]}
    label_to_cat = coco_category_map(gt.dataset["categories"], id2label)
    results, img_ids = [], []
    for n in names:
        im = by_file[n]
        img_ids.append(im["id"])
        lg, bx = read_dump(Path(dump_dir) / f"{Path(n).stem}.bin")
        d = postprocess(lg, bx, im["width"], im["height"], top_k=100, score_threshold=0.0)
        for b, s, l in zip(d.boxes, d.scores, d.labels):
            results.append({"image_id": im["id"], "category_id": label_to_cat[int(l)],
                            "bbox": [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])],
                            "score": float(s)})
    with contextlib.redirect_stdout(io.StringIO()):
        dt = gt.loadRes(results)
        ev = COCOeval(gt, dt, "bbox")
        ev.params.imgIds = img_ids
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return {k: float(v) for k, v in zip(STAT_NAMES, ev.stats)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dump-dir", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--list", default="data/coco/eval_files.txt")
    p.add_argument("--ann", default="data/coco/annotations/instances_val2017.json")
    p.add_argument("--model", default="data/models/rtdetr_r18vd")
    p.add_argument("--max-images", type=int, default=None)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from rt3d.labels import id2label

    names = read_list(a.list, a.max_images)
    stats = evaluate(a.dump_dir, names, a.ann, id2label(a.model))
    res = {"name": a.name, "dump_dir": a.dump_dir, "images": len(names), "subset": a.list,
           "coco_bbox": stats}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2) + "\n")
    print(f"{a.name}: AP {stats['AP']:.4f} AP50 {stats['AP50']:.4f} ({len(names)} images)")


if __name__ == "__main__":
    main()
