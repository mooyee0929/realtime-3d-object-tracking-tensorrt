"""Do the KITTI 2015 stereo training frames (what the GMStereo "kitti15" weights were fine-tuned
on) appear in the KITTI tracking sequences?

KITTI publishes a raw-data mapping for the 2015 training set (devkit_scene_flow:
mapping/train_mapping.txt, 142 of 200 images mapped, the rest from drives outside the public raw
release) but none for the tracking benchmark. So the check is done on the images themselves:
every 2015 training image (frames _10 and _11) is compared with every tracking training frame
(image_02, all 21 sequences) on a 124x37 grayscale thumbnail; the nearest frame is then compared at
full resolution. Both benchmarks store rectified raw camera-2 images losslessly (PNG), so a frame
present in both gives a full-resolution mean absolute difference of ~0. Each 2015 image's raw
drive (from the mapping file) is reported next to its nearest tracking frame.

    python scripts/check_kitti15_overlap.py --kitti15 <dir with training/image_2> \
        --mapping <devkit>/mapping/train_mapping.txt --out results/improve/kitti15_overlap.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rt3d.kitti import TRACKING_VAL_SEQS, kitti_root, tracking_training_dir  # noqa: E402

TW, TH = 124, 37


def thumb(path: str) -> np.ndarray:
    im = Image.open(path).convert("L")
    return np.asarray(im.resize((TW, TH), Image.BOX), dtype=np.float32)


def full(path: str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"), dtype=np.float32)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kitti15", required=True)
    p.add_argument("--mapping", required=True)
    p.add_argument("--kitti-root", default=None)
    p.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    p.add_argument("--out", required=True)
    a = p.parse_args()

    training = tracking_training_dir(kitti_root(a.kitti_root))
    seqs = sorted(d.name for d in (training / "image_02").iterdir() if d.is_dir())
    trk = [(s, f) for s in seqs for f in sorted((training / "image_02" / s).glob("*.png"))]
    k15 = sorted((Path(a.kitti15) / "training" / "image_2").glob("*.png"))
    mapping = Path(a.mapping).read_text().splitlines()
    with Pool(a.workers) as pool:
        T = np.stack(pool.map(thumb, [str(f) for _, f in trk], chunksize=64))
        Q = np.stack(pool.map(thumb, [str(f) for f in k15], chunksize=8))
    T -= T.mean(axis=(1, 2), keepdims=True)
    Q -= Q.mean(axis=(1, 2), keepdims=True)
    rows = []
    for qi, f in enumerate(k15):
        d = np.abs(T - Q[qi]).mean(axis=(1, 2))
        order = np.argsort(d)[:2]
        s, tf = trk[order[0]]
        a_img, b_img = full(str(f)), full(str(tf))
        mad = float(np.abs(a_img - b_img).mean()) if a_img.shape == b_img.shape else None
        idx = int(f.stem.split("_")[0])
        m = mapping[idx].split() if idx < len(mapping) else []
        rows.append({"kitti15_image": f.name, "raw_drive": m[1] if m else None,
                     "raw_frame": int(m[2]) if m else None,
                     "nearest_tracking_seq": s, "nearest_tracking_frame": int(tf.stem),
                     "thumb_dist": float(d[order[0]]), "second_thumb_dist": float(d[order[1]]),
                     "full_res_mean_abs_diff": mad})
    same = [r for r in rows if r["full_res_mean_abs_diff"] is not None and r["full_res_mean_abs_diff"] < 1.0]
    val = sorted(TRACKING_VAL_SEQS)
    in_val = [r for r in same if r["nearest_tracking_seq"] in val]
    seq_to_drive = {}
    for r in same:
        if r["raw_drive"]:
            seq_to_drive.setdefault(r["nearest_tracking_seq"], set()).add(r["raw_drive"])
    res = {
        "method": "thumbnail nearest neighbour over all tracking training frames, then full-resolution "
                  "mean absolute grey-level difference; identical frame if < 1.0",
        "kitti15_images": len(rows), "tracking_frames": len(trk),
        "identical_frames": len(same),
        "identical_frames_in_val_sequences": len(in_val),
        "val_sequences_with_identical_frames": sorted({r["nearest_tracking_seq"] for r in in_val}),
        "kitti15_scenes_in_val": sorted({r["kitti15_image"].split("_")[0] for r in in_val}),
        "tracking_seq_to_raw_drive_from_matches": {k: sorted(v) for k, v in sorted(seq_to_drive.items())},
        "full_res_mad_quantiles_unmatched": [float(np.quantile([r["full_res_mean_abs_diff"] for r in rows
                                                                if r not in same and r["full_res_mean_abs_diff"] is not None], q))
                                             for q in (0.0, 0.5)] if len(same) < len(rows) else None,
        "rows": rows}
    Path(a.out).write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
