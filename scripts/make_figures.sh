#!/usr/bin/env bash
# README figures (CPU only, a few minutes): the KITTI demo clip and the charts.
#   1. track_dets on the cached TensorRT FP16 detections of validation sequence 0001, once with
#      the camera height-prior lift and once with camera + LiDAR late fusion (the cv_lift_height_prior
#      and cv_fusion variants of the tables, with the LiDAR parameters fitted on the training
#      sequences, results/kitti/lidar_params.txt), and camera-only with the GMStereo (KITTI 2015)
#      depth maps of rt3d.depth_maps (depth_fusion_gm_kitti15 of results/improve, parameters in
#      results/improve/lift/gm_kitti15/params.txt);
#   2. scripts/make_demo.py renders frames 255-344 (9 s) -> assets/demo_kitti_0001.webp, an MP4 and
#      a still of the three bird's-eye views;
#   3. scripts/make_charts.py draws the charts from results/**/*.json.
# Needs results/raw/kitti_dets/trt_fp16 (slurm/kitti_eval.sbatch) and $KITTI_ROOT with image_02,
# label_02, calib, oxts and velodyne, and $STEREO_DEPTH (gm_kitti15 depth maps). Usage: scripts/make_figures.sh   (from the repository root)
set -euo pipefail
source scripts/env_greatlakes.sh
PY="$RT3D_PY"
export KITTI_ROOT="${KITTI_ROOT:-/scratch/cse584f26_class_root/cse584f26_class/$USER/kitti/tracking}"
SEQ=0001 START=255 FRAMES=90 POSTER=300
T="$KITTI_ROOT/training"
STEREO_DEPTH="${STEREO_DEPTH:-/scratch/cse584f26_class_root/cse584f26_class/$USER/rt3d_improve/depth/gm_kitti15}"
WORK="${TMPDIR:-/tmp}/rt3d_figures_$$"
mkdir -p "$WORK" assets
trap 'rm -rf "$WORK"' EXIT

BIN=build-figures
cmake -S . -B $BIN -DCMAKE_BUILD_TYPE=Release -DRT3D_BUILD_TESTS=OFF >/dev/null
cmake --build $BIN -j "${SLURM_CPUS_PER_TASK:-4}" --target track_dets 2>&1 | grep -E "error" || true
read -r -a STEREO_FLAGS < results/improve/lift/gm_kitti15/params.txt
read -r -a LIDAR_FLAGS < <(sed 's/^.*split: //' results/kitti/lidar_params.txt)
common=(--dets "results/raw/kitti_dets/trt_fp16/$SEQ.txt" --calib "$T/calib/$SEQ.txt"
        --oxts "$T/oxts/$SEQ.txt" --lift height)
./$BIN/track_dets "${common[@]}" --out "$WORK/camera.txt"
./$BIN/track_dets "${common[@]}" --out "$WORK/fusion.txt" --lidar-dir "$T/velodyne/$SEQ" \
  "${LIDAR_FLAGS[@]}"
./$BIN/track_dets "${common[@]}" --out "$WORK/stereo.txt" --depth-file "$STEREO_DEPTH/$SEQ.u16" \
  "${STEREO_FLAGS[@]}"

"$PY" scripts/make_demo.py --kitti-root "$KITTI_ROOT" --seq "$SEQ" --start "$START" \
  --frames "$FRAMES" --camera "$WORK/camera.txt" --fusion "$WORK/fusion.txt" --out-dir "$WORK/frames" \
  --stereo "$WORK/stereo.txt" --stereo-title "Camera only: stereo depth" \
  --webp "assets/demo_kitti_$SEQ.webp" --poster "assets/bev_kitti_${SEQ}_$POSTER.png" \
  --poster-frame "$POSTER"
ffmpeg -v error -y -framerate 10 -i "$WORK/frames/%04d.png" -c:v libx264 -pix_fmt yuv420p -crf 26 \
  -movflags +faststart "assets/demo_kitti_$SEQ.mp4"
"$PY" scripts/make_charts.py --out assets
du -sh assets/*
