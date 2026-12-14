# realtime-3d-object-tracking-tensorrt

輸入行車影片與相機內參，即時輸出每個物體在 3D 世界座標的軌跡（鳥瞰圖）。整條鏈在 C++ 裡跑，而且量得出從 PyTorch 到 TensorRT 每一步損失了什麼。

優先度 P1，第一波（2026-12-14 – 2027-01-10，可延到第二波前半），約 90 人時，15–25 GPU 小時（2026-12-13 加入 LiDAR 對照，多約 10 人時）。總覽見 `cv-portfolio-roadmap`。

## 要證明什麼

能把一個模型從訓練框架帶到即時的 C++ pipeline，並且對部署後的品質與延遲負責。這是 perception 工程職缺最直接在看的能力：Zoox 的 Perception Deployment 職缺明寫 ONNX／TensorRT 轉換、latency benchmark 與 model quality parity；Shield AI、Anduril 的 perception 職缺要 C++ 加 state estimation。

## 範圍

1. 偵測：real-time DETR 系（D-FINE 或 RT-DETR，Apache 2.0，實作前再核對 LICENSE；不用 AGPL 的模型），在 KITTI 上 fine-tune Car／Pedestrian／Cyclist
2. 深度與 3D lifting，三種相機作法做消融：地平面幾何、單目 metric depth、雙目；另加 LiDAR 當對照組（見下一項）
3. LiDAR 對照與融合：KITTI velodyne 點雲投影到影像，取偵測框內點的深度當 3D 位置，作為相機方案的上限；camera–LiDAR late fusion（框內有足夠 LiDAR 點時用 LiDAR 深度，否則退回相機深度，並在 EKF 裡給不同的量測雜訊）；把 64 線降採樣成 32／16 線，量便宜 LiDAR 的掉幅
4. 追蹤：自己寫的 EKF（constant velocity，再比 CTRV）、Mahalanobis gating、Hungarian association、用 KITTI oxts 做 ego-motion 補償
5. C++ runtime：ONNX Runtime backend（Mac 用 CoreML EP，NVIDIA 用 CUDA／TensorRT EP）與原生 TensorRT backend；前後處理都在 C++；stage 之間用 bounded queue；內建 latency 量測
6. 部署研究：FP32／FP16／INT8（PTQ 加 calibration set）

Stretch：ROS 2 node、nuScenes-mini 六相機版本。

## 成果

- 部署對照表：各精度的 mAP 差、HOTA 差、latency p50／p99、GPU 記憶體；至少三個平台（Mac M3 CoreML、一張入門 GPU、一張高階 GPU）
- Parity 測試：同一張圖在 PyTorch、ONNX、TensorRT 的輸出差異，寫成自動化測試
- 追蹤品質：KITTI tracking 驗證集 HOTA／MOTA／IDF1（TrackEval）、依距離分桶的 3D 定位誤差
- 深度消融：三種相機 3D lifting 對追蹤指標的影響，加 LiDAR 上限與 late fusion；依距離分桶看相機深度誤差怎麼隨距離變大
- LiDAR 線數：64／32／16 線時的 HOTA 與定位誤差
- Demo：原始影片與鳥瞰軌跡並排，角落顯示即時 latency

## 怎麼部署

- `track run --video x.mp4 --backend {onnx,trt}`
- Docker image（TensorRT base）
- 匯出腳本：PyTorch → ONNX → TensorRT engine，含 INT8 calibration

## 里程碑

- [x] M1 KITTI dataloader、偵測器 fine-tune、PyTorch baseline mAP
- [x] M2 ONNX 匯出、parity 測試、C++ ONNX Runtime 推論（Mac CoreML EP）
- [x] M3 3D lifting 三種作法、C++ EKF tracker、TrackEval HOTA
- [x] M3b LiDAR 投影與上限、camera–LiDAR late fusion、降線數實驗
- [x] M4 TensorRT backend、FP16／INT8、租 GPU 量 latency
- [x] M5 Docker、demo 影片、英文 README 與數字表

## 資料與算力

- KITTI tracking 與 object detection（註冊後下載，非商用）；LiDAR 用 KITTI tracking 的 velodyne（36.8 GB，2026-12-13 下載）
- Fine-tune 與 TensorRT 量測需要 NVIDIA GPU；本機只能驗 ONNX Runtime 路徑，所以 TensorRT 的數字集中在租用時段一次量完

## 相依套件

CMake、Eigen、OpenCV、ONNX Runtime、TensorRT、Catch2；Python 端 PyTorch、onnx、TrackEval。

## 做完要能白板講

- Kalman filter 與 EKF 的推導，Q／R 怎麼調
- Data association 失敗的型態（ID switch、遮擋、新生與消失）
- 量化為什麼掉點，哪些層對 INT8 敏感
- Parity 壞掉的常見原因：resize 插值、normalize、色彩通道順序
- Latency budget 怎麼分，p99 為什麼比平均重要
- LiDAR 點怎麼投影到影像（velodyne → camera 外參、rectification、內參），點落在框內但屬於背景時怎麼處理
- 相機深度誤差為什麼隨距離快速變大，LiDAR 為什麼不會；什麼情況下相機仍然有優勢

## 和其他 repo 的關係

獨立。`bev-perception-nuscenes` 是同一條線的多相機版本，兩者的 ONNX 匯出與 latency 量測工具可以互相參考。
