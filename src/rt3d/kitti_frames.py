"""Frame lists for the C++ tools (track --image-list, bench_detector --list,
build_engine --calib-list) over KITTI tracking sequences.

    python -m rt3d.kitti_frames --seqs val --image-root $TMPDIR/kitti --out-dir lists/
    python -m rt3d.kitti_frames --seqs train --stride 14 --image-zip $KITTI_IMAGE_ZIP --single calib.txt

With --image-root, frames are <image-root>/training/image_02/<seq>/<frame>.png (e.g. the
sequences unzipped to node-local disk); with --image-zip, "<zip>::training/image_02/...".
"""

from __future__ import annotations

import argparse
from pathlib import Path

from rt3d.kitti import (TRACKING_TRAIN_SEQS, TRACKING_VAL_SEQS, kitti_root, sequence_length,
                        tracking_training_dir)


def frame_spec(seq: str, frame: int, image_root: str | None, image_zip: str | None) -> str:
    member = f"training/image_02/{seq}/{frame:06d}.png"
    if image_zip:
        return f"{image_zip}::{member}"
    return str(Path(image_root) / member)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kitti-root", default=None)
    p.add_argument("--seqs", default="val", help="val | train | comma-separated ids")
    p.add_argument("--image-root", default=None)
    p.add_argument("--image-zip", default=None)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--out-dir", default=None, help="one <seq>.txt per sequence")
    p.add_argument("--single", default=None, help="one list over all sequences")
    a = p.parse_args()
    if (a.image_root is None) == (a.image_zip is None):
        raise SystemExit("give exactly one of --image-root / --image-zip")
    training = tracking_training_dir(kitti_root(a.kitti_root))
    seqs = {"val": TRACKING_VAL_SEQS, "train": TRACKING_TRAIN_SEQS}.get(a.seqs) or tuple(a.seqs.split(","))
    every = []
    for s in seqs:
        frames = [frame_spec(s, f, a.image_root, a.image_zip)
                  for f in range(0, sequence_length(training, s), a.stride)]
        every += frames
        if a.out_dir:
            Path(a.out_dir).mkdir(parents=True, exist_ok=True)
            (Path(a.out_dir) / f"{s}.txt").write_text("\n".join(frames) + "\n")
    if a.single:
        Path(a.single).parent.mkdir(parents=True, exist_ok=True)
        Path(a.single).write_text("\n".join(every) + "\n")
    print(f"{len(seqs)} sequences, {len(every)} frames")


if __name__ == "__main__":
    main()
