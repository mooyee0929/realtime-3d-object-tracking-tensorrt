#!/bin/bash
#SBATCH --job-name=rt3d-deploy
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:30:00
#SBATCH --output=results/logs/%x-%j.log
# scripts/improve_deploy.sh on one GPU. Partition and account on the command line:
#   sbatch -A <account> -p gpu slurm/improve_deploy.sbatch          (V100)
#   sbatch -A <account> -p gpu_mig40 slurm/improve_deploy.sbatch    (A100 MIG 3g.40gb)
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
S="${TMPDIR:-/tmp}/improve_deploy_${SLURM_JOB_ID}.sh"; cp scripts/improve_deploy.sh "$S"
bash "$S"
