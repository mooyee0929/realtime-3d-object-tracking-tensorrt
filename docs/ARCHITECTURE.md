# Architecture

Map of the code, for reading it in order. The Chinese `README.md` is the project plan; the
English README is written when the project is finished.

## Data flow

```
video / image files
  -> reader thread (ffmpeg rawvideo pipe or stb_image)            cpp/apps/track.cpp
  -> BoundedQueue<Frame>(4)                                        cpp/include/rt3d/bounded_queue.hpp
  -> detector thread
       preprocess_bilinear_chw  (resize 640x640, /255, CHW)        cpp/src/image.cpp
       Detector::infer          (TensorRT or ONNX Runtime)         cpp/src/trt_detector.cpp, ort_detector.cpp
       postprocess_rtdetr       (sigmoid top-k, cxcywh -> xyxy)    cpp/src/postprocess.cpp
  -> BoundedQueue<DetFrame>(4)
  -> main thread
       lift_box_with            (ground plane / height prior / fused; pixel noise -> metric
                                 covariance)                        cpp/src/lifting.cpp
       [lift_box_lidar]         (in-box Velodyne cluster; late fusion in track_dets)  cpp/src/lidar.cpp
       MultiObjectTracker::step (EKF predict, gating, Hungarian, update, birth/death)
                                                                    cpp/src/tracker.cpp, ekf.cpp, hungarian.cpp
       BevRenderer + ffmpeg encoder / PNG / KITTI result rows       cpp/src/bev_render.cpp, kitti_io.cpp
```

## Frames

| Frame | Axes | Where |
|---|---|---|
| camera | x right, y down, z forward | detector boxes, KITTI `location` (rectified camera 0) |
| Velodyne | x forward, y left, z up | KITTI scans; `R_rect * Tr_velo_cam` maps to camera |
| level | camera with pitch removed | `PinholeCamera::level_from_camera` |
| ego (BEV) | x forward, y left, origin on the ground below the camera | lifted detections |
| world | first OXTS pose at the origin, x east, y north | tracker state (`Pose2 world_from_ego`) |

With `TrackerParams::ego_compensation = false` the tracker treats each ego frame as the world
frame; this is the ablation in `results/tracking_sim.json`.

## One definition per step

Every backend runs the same C++ pre- and post-processing, and the Python reference
(`src/rt3d/preprocess.py`, `postprocess.py`) mirrors them line for line; unit tests on both
sides check the same numbers (`cpp/tests/test_image.cpp` <-> `tests/test_preprocess.py`,
`cpp/tests/test_postprocess.cpp` <-> `tests/test_postprocess.py`). Parity between backends is
then a property of the network alone.

Raw network outputs are the exchange format (`src/rt3d/dumps.py`): PyTorch, ONNX Runtime
(Python or C++) and TensorRT (C++) all write `<image>.bin` files, and one Python code path turns
them into COCO mAP (`rt3d.coco_eval`) and parity numbers (`rt3d.parity`).

## Evaluation on KITTI

`scripts/kitti_pipeline.sh` fine-tunes on the 10 AB3DMOT training sequences and evaluates on the
11 validation sequences. The C++ `track run` writes both the detections (`--dets-out`) and the
tracks; `track_dets` re-runs only the tracker on cached detections (or on ground-truth boxes as
an oracle), so tracker ablations cost milliseconds per sequence and isolate the tracker from the
detector. `rt3d.kitti_track_eval` scores every variant with TrackEval (HOTA, CLEAR, Identity).

LiDAR (M3b) enters only through lifting: `project_scan` puts the Velodyne points into the image,
`lift_box_lidar` takes the near-surface cluster inside a box and gives a BEV position with its
own measurement noise. Late fusion uses it when the box has enough points and the camera lift
otherwise, so the tracker, gating and association are unchanged. `lift_eval` measures every
lifting method against the labelled 3-D centres; the LiDAR centre offset and noise are fitted on
the training sequences (`scripts/kitti_lidar.sh`). Beam reduction keeps every 2nd / 4th ring of
an elevation binning of the HDL-64E (`hdl64_ring`), an approximation of a 32 / 16-beam sensor.

## Evaluation without KITTI

- Detector deployment: COCO-pretrained RT-DETR on 500 COCO val2017 images (accuracy, parity,
  latency). The same scripts run on a KITTI fine-tuned checkpoint once KITTI is available.
- Tracking: `cpp/src/sim.cpp` simulates a moving KITTI-like camera with cars and pedestrians,
  projects their 3-D boxes, and corrupts the 2-D boxes with noise, misses, occlusion and false
  positives. `evaluate_tracking` lifts, tracks and scores (CLEAR-MOT, IDF1) against exact ground
  truth. `sim_eval` runs the ablations.

## Files

| Path | What |
|---|---|
| `cpp/include/rt3d/*.hpp` | public C++ API, one header per component |
| `cpp/apps/track.cpp` | `track run`: the real-time pipeline |
| `cpp/apps/bench_detector.cpp` | latency per stage + raw-output dumps for any backend |
| `cpp/apps/build_engine.cpp` | ONNX -> TensorRT engine (FP32/FP16/INT8 with calibration) |
| `cpp/apps/sim_eval.cpp` | tracking ablations on simulated scenes |
| `cpp/apps/track_dets.cpp` | tracker only, on KITTI box files (detector cache or oracle), optional LiDAR fusion |
| `cpp/apps/lift_eval.cpp` | camera vs LiDAR lifting error against KITTI 3-D labels |
| `src/rt3d/` | export, backends, parity, COCO eval, KITTI parsing and fine-tuning |
| `scripts/cpu_pipeline.sh`, `scripts/gpu_pipeline.sh` | everything behind `make bench` |
| `scripts/kitti_pipeline.sh`, `scripts/kitti_lidar.sh` | everything behind `make kitti` |
| `scripts/render_tables.py` | `results/README.md` from `results/**/*.json` |
| `third_party/` | stb_image (public domain / MIT), ONNX Runtime 1.32 C/C++ headers (MIT) |
