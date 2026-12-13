# Data

Nothing in `data/` is committed except this file. Total footprint today: ~180 MB.

## Downloaded automatically (public)

| What | Where | Size | License |
|---|---|---|---|
| RT-DETR R18 COCO weights (`PekingU/rtdetr_r18vd`, Hugging Face) | `data/models/rtdetr_r18vd/` | 81 MB | Apache-2.0 (model card); upstream code lyuwenyu/RT-DETR is Apache-2.0 |
| COCO val2017 annotations | `data/coco/annotations/instances_val2017.json` | 20 MB | CC BY 4.0 |
| 800 COCO val2017 images: first 500 by id for evaluation (`eval_files.txt`), next 300 for INT8 calibration (`calib_files.txt`) | `data/coco/val2017/` | 49 MB | Flickr terms per image (see COCO) |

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

The INT8 calibration set and the evaluation set are disjoint.

## KITTI (manual, needs registration)

KITTI is not downloaded by any script here: its terms require each user to register at
<https://www.cvlibs.net/datasets/kitti/> and it is licensed CC BY-NC-SA 3.0 (non-commercial).
After registering, download into a directory **outside `$HOME`** if your home quota is small,
and point the code at it:

```bash
export KITTI_ROOT=/path/to/kitti   # every Python entry point also accepts --kitti-root
```

Expected layout (the archive names are those on the KITTI download pages):

```
$KITTI_ROOT/
  object/training/{image_2,label_2,calib}/      # 2D object: left color images (12 GB),
                                                # training labels (5 MB), calibration (16 MB)
  tracking/training/{image_02,label_02,calib,oxts}/   # tracking: left color images (15 GB),
                                                      # labels, calibration, GPS/IMU (oxts)
```

Used by:

- `python -m rt3d.finetune --kitti-root $KITTI_ROOT ...` (detector fine-tuning, M1)
- `./build/track run --images $KITTI_ROOT/tracking/training/image_02/0000 --calib .../calib/0000.txt --oxts .../oxts/0000.txt --kitti-out ...` (tracking, M3; the output is in the format TrackEval's KITTI benchmark reads)

The format parsers are tested on a synthetic sample written by
`rt3d.kitti.write_synthetic_sample`, so no KITTI file is needed for the test suite.
