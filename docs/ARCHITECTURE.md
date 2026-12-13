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
       lift_box                 (flat ground, pixel noise -> metric covariance)  cpp/src/lifting.cpp
       MultiObjectTracker::step (EKF predict, gating, Hungarian, update, birth/death)
                                                                    cpp/src/tracker.cpp, ekf.cpp, hungarian.cpp
       BevRenderer + ffmpeg encoder / PNG / KITTI result rows       cpp/src/bev_render.cpp, kitti_io.cpp
```

## Frames

| Frame | Axes | Where |
|---|---|---|
| camera | x right, y down, z forward | detector boxes, KITTI `location` |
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
| `src/rt3d/` | export, backends, parity, COCO eval, KITTI parsing and fine-tuning |
| `scripts/cpu_pipeline.sh`, `scripts/gpu_pipeline.sh` | everything behind `make bench` |
| `scripts/render_tables.py` | `results/README.md` from `results/**/*.json` |
| `third_party/` | stb_image (public domain / MIT), ONNX Runtime 1.32 C/C++ headers (MIT) |
