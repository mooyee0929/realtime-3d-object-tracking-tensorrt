#!/bin/bash
#SBATCH --job-name=rt3d-depth-gpu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --output=results/logs/%x-%j.log
# Improvements, step 1 (GPU): learned depth for camera-only lifting, all 21 tracking training
# sequences. Needs image_03 (slurm/improve_depth_cpu.sbatch) for the stereo network.
#   GMStereo (unimatch, MIT), Scene Flow checkpoint: zero-shot, no KITTI images in training.
#   GMStereo KITTI 2015 checkpoint: fine-tuned on the 200 KITTI 2015 stereo frames (raw-data
#     drives; may share scenes with the tracking sequences, so reported separately).
#   Depth Anything V2 metric outdoor Small (monocular, trained on Virtual KITTI 2).
#   sbatch -A <account> slurm/improve_depth_gpu.sbatch [methods]
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
module load python/3.12.1 cuda >/dev/null 2>&1 || true
source ~/venvs/cv/bin/activate
S=/scratch/cse584f26_class_root/cse584f26_class/$USER
export KITTI_ROOT=$S/kitti/tracking HF_HOME=$S/hf_cache PYTHONPATH=src
D=$S/rt3d_improve/depth M=$S/rt3d_improve/models U=$S/rt3d_improve/unimatch
METHODS="${1:-gm_sceneflow,dav2_small,gm_kitti15}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
for m in ${METHODS//,/ }; do
  case $m in
    gm_sceneflow) python -m rt3d.depth_maps --method gmstereo --unimatch $U \
                    --weights $M/gmstereo-scale2-regrefine3-resumeflowthings-sceneflow-f724fee6.pth --out $D/$m ;;
    gm_kitti15)   python -m rt3d.depth_maps --method gmstereo --unimatch $U \
                    --weights $M/gmstereo-scale2-regrefine3-resumeflowthings-kitti15-04487ebf.pth --out $D/$m ;;
    dav2_small)   python -m rt3d.depth_maps --method dav2 \
                    --hf-model depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf --out $D/$m ;;
    dav2_large)   python -m rt3d.depth_maps --method dav2 \
                    --hf-model depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf --out $D/$m ;;
  esac || echo "method $m failed"
done
