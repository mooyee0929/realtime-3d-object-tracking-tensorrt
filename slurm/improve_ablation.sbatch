#!/bin/bash
#SBATCH --job-name=rt3d-ablation
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=results/logs/%x-%j.log
# CPU: final tracker ablation (one change per row vs the shipped baseline, paired bootstrap over
# sequences), including depth-fusion lifting with the parameters fitted by improve_lift.sh.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source scripts/env_greatlakes.sh
export PYTHONPATH=src KITTI_ROOT=/scratch/cse584f26_class_root/cse584f26_class/$USER/kitti/tracking
CFG="${TMPDIR:-/tmp}/rt3d_ablation_${SLURM_JOB_ID}.json"
"$RT3D_PY" - "$CFG" <<'PY'
import json, sys
from pathlib import Path
tuned = "--low-score-thr 0.3 --accel-std 4.0 --score-thr 0.5"
rows = [["baseline", "--lift height"],
        ["bytetrack_low_0.3", "--lift height --low-score-thr 0.3"],
        ["image_iou_cost_w2", "--lift height --iou-weight 2"],
        ["tuned_filter", f"--lift height {tuned}"]]
for m in ("sgbm", "gm_sceneflow", "gm_kitti15", "dav2_small"):
    p = Path(f"results/improve/lift/{m}/params.txt")
    if p.exists():
        fl = f"--depth-file {{depth:{m}}} --lift height {p.read_text().strip()}"
        rows += [[f"depth_fusion_{m}", fl], [f"tuned_depth_fusion_{m}", f"{fl} {tuned}"]]
Path(sys.argv[1]).write_text(json.dumps(rows))
PY
"$RT3D_PY" scripts/tracker_ablation.py --configs "$CFG" --out results/improve/tracker_ablation.json
