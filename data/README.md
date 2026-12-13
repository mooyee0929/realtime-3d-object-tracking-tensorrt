# Data

Nothing in `data/` is committed except this file. Total footprint today: ~620 MB (KITTI lives outside the repository, see below).

## Downloaded automatically (public)

| What | Where | Size | License |
|---|---|---|---|
| RT-DETR R18 COCO weights (`PekingU/rtdetr_r18vd`, Hugging Face) | `data/models/rtdetr_r18vd/` | 81 MB | Apache-2.0 (model card); upstream code lyuwenyu/RT-DETR is Apache-2.0 |
| COCO val2017 annotations | `data/coco/annotations/instances_val2017.json` | 20 MB | CC BY 4.0 |
| 800 COCO val2017 images: first 500 by id for evaluation (`eval_files.txt`), next 300 for INT8 calibration (`calib_files.txt`) | `data/coco/val2017/` | 49 MB | Flickr terms per image (see COCO) |
| Lossless PNG copies of the first 100 evaluation images (`parity_files.txt`), for backend parity: JPEG decoders differ (stb_image vs PIL, max pixel difference 0.011), PNG decoding is exact | `data/coco/val2017_png/` | ~450 MB | as above |

```bash
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("PekingU/rtdetr_r18vd", local_dir="data/models/rtdetr_r18vd")
PY
mkdir -p data/coco && cd data/coco
curl -LO http://images.cocodataset.org/annotations/annotations_trainval2017.zip
unzip -o annotations_trainval2017.zip annotations/instances_val2017.json && rm annotations_trainval2017.zip
python - <<'PY'
import json
d = json.load(open("annotations/instances_val2017.json"))
ims = sorted(d["images"], key=lambda x: x["id"])
open("eval_files.txt", "w").write("\n".join(i["file_name"] for i in ims[:500]) + "\n")
open("calib_files.txt", "w").write("\n".join(i["file_name"] for i in ims[500:800]) + "\n")
PY
mkdir -p val2017 && cat eval_files.txt calib_files.txt | \
  xargs -P 8 -I{} curl -sSf -o val2017/{} http://images.cocodataset.org/val2017/{}
```

```bash
cd data/coco && python - <<'PY'
from pathlib import Path
from PIL import Image
Path("val2017_png").mkdir(exist_ok=True)
names = open("eval_files.txt").read().split()[:100]
for n in names:
    Image.open(f"val2017/{n}").convert("RGB").save(f"val2017_png/{Path(n).stem}.png")
open("parity_files.txt", "w").write("\n".join(Path(n).stem + ".png" for n in names) + "\n")
PY
```

The INT8 calibration set and the evaluation set are disjoint.

## KITTI (manual, needs registration)

KITTI is not downloaded by any script here: its terms require each user to register at
<https://www.cvlibs.net/datasets/kitti/> and it is licensed CC BY-NC-SA 3.0 (non-commercial).
After registering, download into a directory **outside `$HOME`** if your home quota is small,
and point the code at it:

```bash
export KITTI_ROOT=/path/to/kitti   # every Python entry point also accepts --kitti-root
```

Expected layout (the archive names are those on the KITTI download pages). The tracking
benchmark is what M1, M3 and M3b use; `KITTI_ROOT` may point at the `tracking` directory or at
its parent:

```
$KITTI_ROOT/                       # e.g. .../kitti/tracking
  training/
    image_02/<seq>/<frame>.png     # left colour camera, 21 sequences, 8,008 frames (15 GB)
    label_02/<seq>.txt             # tracking labels
    calib/<seq>.txt                # P2, R_rect, Tr_velo_cam
    oxts/<seq>.txt                 # GPS/IMU, one line per frame (ego motion)
    velodyne/<seq>/<frame>.bin     # M3b only: HDL-64E scans, float32 x y z reflectance
```

Split (AB3DMOT convention, `rt3d.kitti.TRACKING_VAL_SEQS`): validation sequences 0001, 0006,
0008, 0010, 0012, 0013, 0014, 0015, 0016, 0018, 0019; the other 10 are for training. Nothing is
tuned on the validation sequences: the detector is fine-tuned on the training sequences and the
LiDAR lifting parameters are fitted on them too.

On Great Lakes the extracted copy used for the results is read-only at
`/scratch/cse584f26_class_root/cse584f26_class/fsyang/kitti/tracking`; checkpoints go to
`$RT3D_WORK/runs` (default `/scratch/cse595f26_class_root/cse595f26_class/fsyang/rt3d`, a few large
files only: that fileset is near its file-count limit), and everything else to node-local
`$TMPDIR`. `KITTI_IMAGE_ZIP` (or `--image-zip`) reads frames straight from
`data_tracking_image_2.zip` instead of extracted PNGs, for filesystems where extracting
8,008 files is not an option (about 120 ms per frame through `unzip -p` in C++).

Used by:

- `scripts/kitti_pipeline.sh train|eval` (`slurm/kitti_train.sbatch`, `slurm/kitti_eval.sbatch`):
  fine-tuning (M1), TensorRT engines at 1280x384, detection AP, TrackEval HOTA/MOTA/IDF1 (M3)
- `scripts/kitti_lidar.sh` (`slurm/kitti_lidar.sbatch`): camera vs LiDAR lifting, late fusion,
  beam reduction (M3b)
- `./build/track run --image-list frames.txt --calib calib/0001.txt --oxts oxts/0001.txt --kitti-out ...`
  and `./build/track_dets --dets <boxes>.txt --calib ... --oxts ... [--lidar-dir velodyne/0001]`

The format parsers are tested on a synthetic sample written by
`rt3d.kitti.write_synthetic_sample`, and the LiDAR path on a synthetic sequence in
`tests/test_lidar_pipeline.py`, so no KITTI file is needed for the test suite.
