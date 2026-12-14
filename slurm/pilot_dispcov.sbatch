#!/bin/bash
#SBATCH --job-name=dispcov-pilot
#SBATCH --account=cse595f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=results/logs/%x-%j.log
# DispCov-MOT pilot (PILOT.md): dumps, fits, calibration and tracking, CPU only.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
module load python/3.12.1 >/dev/null 2>&1 || true
source scripts/env_greatlakes.sh
"$RT3D_PY" scripts/pilot_dispcov.py "${1:-all}" 2>&1 | grep -v -e '^Evaluating' -e '^$' -e BURST
echo PILOT_DONE
