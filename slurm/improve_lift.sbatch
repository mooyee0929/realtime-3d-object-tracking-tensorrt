#!/bin/bash
#SBATCH --job-name=rt3d-lift
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=results/logs/%x-%j.log
# CPU: scripts/improve_lift.sh for each "<name>=<depth dir>" argument, in turn.
#   sbatch -A <account> slurm/improve_lift.sbatch sgbm=/path/to/depth/sgbm ...
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
for a in "$@"; do bash scripts/improve_lift.sh "${a%%=*}" "${a#*=}"; done
