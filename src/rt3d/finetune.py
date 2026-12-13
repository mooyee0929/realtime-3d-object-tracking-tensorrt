"""Fine-tune RT-DETR on KITTI (Car / Pedestrian / Cyclist).

    # KITTI tracking frames, AB3DMOT sequence split (train 10 / val 11 sequences):
    python -m rt3d.finetune --dataset tracking --kitti-root $KITTI_ROOT \
        --image-zip $KITTI_IMAGE_ZIP --out runs/kitti_trk_r18 --steps 6000 --batch 8 --amp
    # KITTI object detection (random 90/10 split of the training images):
    python -m rt3d.finetune --dataset object --kitti-root $KITTI_ROOT --out runs/kitti_obj_r18

Writes <out>/metrics.jsonl (train loss, val loss, val COCO-style mAP), <out>/best.pt and
<out>/last.pt (state_dicts of rt3d.detector.RTDetrTensorWrapper, loadable by
`python -m rt3d.export_onnx --num-labels 3 --weights <out>/best.pt`).

Validation mAP is COCO-style (IoU 0.50:0.95, all objects) on a held-out split of the KITTI
training set: a proxy for development, not the official KITTI AP with difficulty levels.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from rt3d.detector import DEFAULT_MODEL, RTDetrTensorWrapper
from rt3d.kitti import (TRACKING_TRAIN_SEQS, TRACKING_VAL_SEQS, KittiDetection,
                        KittiTrackingDetection, kitti_root, split_ids)
from rt3d.labels import KITTI_CLASSES
from rt3d.postprocess import postprocess
from rt3d.preprocess import preprocess


def load_for_kitti(model_dir: str | Path) -> RTDetrTensorWrapper:
    from transformers import RTDetrForObjectDetection

    id2label = dict(enumerate(KITTI_CLASSES))
    hf = RTDetrForObjectDetection.from_pretrained(
        str(model_dir), num_labels=len(KITTI_CLASSES), id2label=id2label,
        label2id={v: k for k, v in id2label.items()}, ignore_mismatched_sizes=True)
    return RTDetrTensorWrapper(hf)


class TrainView(torch.utils.data.Dataset):
    """Preprocessed training samples with random horizontal flips (decoding and resizing run
    in DataLoader workers)."""

    def __init__(self, ds, size: tuple[int, int], flip: bool = True):
        self.ds, self.size, self.flip = ds, size, flip

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, i: int):
        img, t = self.ds[i]
        boxes = t["boxes"].copy()
        if self.flip and np.random.random() < 0.5:
            img = img[:, ::-1].copy()
            boxes[:, 0] = 1.0 - boxes[:, 0]
        return preprocess(img, self.size)[0], t["class_labels"], boxes


def collate(batch):
    x = torch.from_numpy(np.stack([b[0] for b in batch]))
    targets = [{"class_labels": torch.from_numpy(b[1]), "boxes": torch.from_numpy(b[2])} for b in batch]
    return x, targets


def worker_init(worker_id: int) -> None:
    np.random.seed((torch.initial_seed() + worker_id) % 2**32)


@torch.no_grad()
def evaluate(model: RTDetrTensorWrapper, ds, size: tuple[int, int], device: str,
             max_images: int | None = None) -> dict:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    model.eval()
    n = len(ds) if max_images is None else min(len(ds), max_images)
    images, anns, dets = [], [], []
    for i in range(n):
        img, t = ds[i]
        h, w = img.shape[:2]
        images.append({"id": i, "width": w, "height": h})
        for c, b in zip(t["class_labels"], t["boxes"]):
            bw, bh = float(b[2] * w), float(b[3] * h)
            anns.append({"id": len(anns) + 1, "image_id": i, "category_id": int(c) + 1,
                         "bbox": [float(b[0] * w - bw / 2), float(b[1] * h - bh / 2), bw, bh],
                         "area": bw * bh, "iscrowd": 0})
        o = model.model(pixel_values=torch.from_numpy(preprocess(img, size)).to(device))
        lg, bx = o.logits, o.pred_boxes
        d = postprocess(lg[0].float().cpu().numpy(), bx[0].float().cpu().numpy(), w, h, top_k=100)
        for b, s, l in zip(d.boxes, d.scores, d.labels):
            dets.append({"image_id": i, "category_id": int(l) + 1, "score": float(s),
                         "bbox": [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])]})
    gt = COCO()
    gt.dataset = {"images": images, "annotations": anns,
                  "categories": [{"id": k + 1, "name": c} for k, c in enumerate(KITTI_CLASSES)]}
    with contextlib.redirect_stdout(io.StringIO()):
        gt.createIndex()
        if not dets:
            return {"AP": 0.0, "AP50": 0.0, "images": n}
        ev = COCOeval(gt, gt.loadRes(dets), "bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    model.train()
    return {"AP": float(ev.stats[0]), "AP50": float(ev.stats[1]), "images": n}


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kitti-root", default=None, help="defaults to $KITTI_ROOT")
    p.add_argument("--dataset", choices=("tracking", "object"), default="tracking")
    p.add_argument("--image-zip", default=None, help="tracking images inside data_tracking_image_2.zip "
                   "(defaults to $KITTI_IMAGE_ZIP)")
    p.add_argument("--train-seqs", default=",".join(TRACKING_TRAIN_SEQS))
    p.add_argument("--val-seqs", default=",".join(TRACKING_VAL_SEQS))
    p.add_argument("--train-stride", type=int, default=1)
    p.add_argument("--val-stride", type=int, default=10)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--model", default=str(DEFAULT_MODEL))
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--backbone-lr", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--input-size", type=int, nargs=2, default=(1280, 384), metavar=("W", "H"))
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--eval-images", type=int, default=None)
    p.add_argument("--amp", action="store_true", help="fp16 autocast (GPU)")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)

    root = kitti_root(a.kitti_root)
    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.dataset == "tracking":
        train = KittiTrackingDetection(root, a.train_seqs.split(","), a.train_stride, a.image_zip)
        val = KittiTrackingDetection(root, a.val_seqs.split(","), a.val_stride, a.image_zip)
    else:
        train_ids, val_ids = split_ids(root, a.val_fraction, a.seed)
        train, val = KittiDetection(root, train_ids), KittiDetection(root, val_ids)
    size = tuple(a.input_size)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({**vars(a), "train_images": len(train),
                                                 "val_images": len(val)}, indent=2))

    model = load_for_kitti(a.model).to(device).train()
    backbone = [p_ for n, p_ in model.named_parameters() if "backbone" in n]
    rest = [p_ for n, p_ in model.named_parameters() if "backbone" not in n]
    opt = torch.optim.AdamW([{"params": backbone, "lr": a.backbone_lr}, {"params": rest, "lr": a.lr}],
                            weight_decay=a.weight_decay)
    base_lrs = [g["lr"] for g in opt.param_groups]
    scaler = torch.amp.GradScaler("cuda", enabled=a.amp and device == "cuda")
    warmup = min(500, max(1, a.steps // 10))
    best_ap, last = -1.0, {}
    log = (out / "metrics.jsonl").open("a")
    sampler = torch.utils.data.RandomSampler(train, replacement=True, num_samples=a.steps * a.batch,
                                             generator=torch.Generator().manual_seed(a.seed))
    loader = torch.utils.data.DataLoader(TrainView(train, size), batch_size=a.batch, sampler=sampler,
                                         num_workers=a.workers, collate_fn=collate,
                                         worker_init_fn=worker_init, pin_memory=device == "cuda",
                                         persistent_workers=a.workers > 0)
    batches = iter(loader)
    t0 = time.time()
    for step in range(1, a.steps + 1):
        f = step / warmup if step <= warmup else 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, a.steps - warmup)))
        for g, lr in zip(opt.param_groups, base_lrs):
            g["lr"] = lr * f
        x, targets = next(batches)
        x = x.to(device, non_blocking=True)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=a.amp and device == "cuda"):
            loss = model.model(pixel_values=x, labels=targets).loss
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
        scaler.step(opt)
        scaler.update()
        last = {"step": step, "loss": float(loss), "lr": opt.param_groups[1]["lr"],
                "elapsed_s": round(time.time() - t0, 1)}
        if step % 50 == 0 or step == a.steps:
            log.write(json.dumps(last) + "\n")
            log.flush()
        if step % a.eval_every == 0 or step == a.steps:
            m = evaluate(model, val, size, device, a.eval_images)
            last.update({f"val_{k}": v for k, v in m.items()})
            log.write(json.dumps(last) + "\n")
            log.flush()
            torch.save(model.state_dict(), out / "last.pt")
            if m["AP"] > best_ap:
                best_ap = m["AP"]
                torch.save(model.state_dict(), out / "best.pt")
    log.close()
    return last


if __name__ == "__main__":
    print(main())
