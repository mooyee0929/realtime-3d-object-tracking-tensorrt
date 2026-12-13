"""PyTorch reference detections on KITTI tracking sequences, in the KITTI detection format
that `track --dets-out` writes (frame -1 type -1 -1 -10 x1 y1 x2 y2 ... score), so PyTorch and
the C++ TensorRT runs are scored by the same code (rt3d.kitti_det_eval, rt3d.kitti_track_eval).

    python -m rt3d.kitti_dets --weights runs/kitti/best.pt --lists lists/ --out-dir dets/torch_fp32
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from rt3d.detector import DEFAULT_MODEL, load_detector
from rt3d.labels import KITTI_CLASSES
from rt3d.postprocess import postprocess
from rt3d.preprocess import load_rgb, preprocess


def format_det(frame: int, cls: int, box, score: float) -> str:
    x1, y1, x2, y2 = (float(v) for v in box)
    return (f"{frame} -1 {KITTI_CLASSES[cls]} -1 -1 -10 {x1:.2f} {y1:.2f} {x2:.2f} {y2:.2f} "
            f"-1 -1 -1 -1000 -1000 -1000 -10 {score:.4f}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=str(DEFAULT_MODEL))
    p.add_argument("--weights", required=True)
    p.add_argument("--lists", required=True, help="directory of <seq>.txt frame lists")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--input-size", type=int, nargs=2, default=(1280, 384), metavar=("W", "H"))
    p.add_argument("--score-thr", type=float, default=0.1)
    a = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_detector(a.model, num_labels=len(KITTI_CLASSES), device="cpu")
    model.load_state_dict(torch.load(a.weights, map_location="cpu", weights_only=True))
    model = model.to(dev).eval()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for lst in sorted(Path(a.lists).glob("*.txt")):
        rows = []
        for frame, path in enumerate(l for l in lst.read_text().splitlines() if l):
            img = load_rgb(path)
            with torch.no_grad():
                lg, bx = model(torch.from_numpy(preprocess(img, tuple(a.input_size))).to(dev))
            d = postprocess(lg[0].float().cpu().numpy(), bx[0].float().cpu().numpy(), img.shape[1],
                            img.shape[0], top_k=100, score_threshold=a.score_thr)
            rows += [format_det(frame, int(c), b, float(s)) for b, s, c in zip(d.boxes, d.scores, d.labels)]
        (out / lst.name).write_text("\n".join(rows) + ("\n" if rows else ""))
        print(f"{lst.stem}: {len(rows)} detections")


if __name__ == "__main__":
    main()
