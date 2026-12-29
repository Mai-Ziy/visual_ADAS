# Autonomous Vehicle Detection

# Autonomous Vehicle Detection

Real-time **lane detection** and **vehicle/object detection** using **OpenCV** and **YOLOv8**.

## Demo Video

▶️ **Watch Demo:** https://youtu.be/QmRKzF9MN3M

This project combines classical computer vision for lane tracking with YOLOv8-based object detection to create a simple autonomous-driving vision demo. It works with a webcam, external camera, or video file and displays a live HUD with lane position, object detections, estimated distance, ego speed, traffic light state, time-to-collision, and threat level.

---

## Features

- Real-time lane detection using OpenCV
- YOLOv8-based vehicle and road-object detection
- Lane overlay with left/right lane visualization
- Estimated lane center offset and lane departure status
- Estimated object distance from bounding box height
- In-lane object checking
- Ego-speed estimation using optical flow
- Traffic light color classification using HSV
- Time-To-Collision estimation
- Threat assessment: `SAFE`, `WARNING`, `DANGER`
- HUD overlay with FPS, lane confidence, detections, speed, TTC, and uptime
- CSV event logging for warning/danger events
- Works with webcam or recorded video
- Screenshot capture during runtime
- Optional video output saving
- Optional lane-only mode for slower hardware

---

## Tech Stack

- Python
- OpenCV
- NumPy
- Ultralytics YOLOv8
- Lucas-Kanade Optical Flow
- HSV Color Segmentation

---

## Project Demo Flow

```text
Input Source (Webcam / Video)
        │
        ├── Lane Detection
        │     ├─ Grayscale Conversion
        │     ├─ Gaussian Blur
        │     ├─ Adaptive Canny Edge Detection
        │     ├─ Region of Interest Mask
        │     ├─ Hough Line Transform
        │     └─ Lane Classification + Temporal Smoothing
        │
        ├── Object Detection
        │     ├─ YOLOv8 Inference
        │     ├─ Bounding Boxes
        │     ├─ Class Labels
        │     ├─ Distance Estimation
        │     └─ In-lane Object Check
        │
        ├── Ego Speed Estimation
        │     ├─ Feature Point Detection
        │     ├─ Lucas-Kanade Optical Flow
        │     └─ Pixel Motion to Speed Approximation
        │
        ├── Traffic Light Classification
        │     ├─ Traffic Light Detection
        │     ├─ HSV Color Segmentation
        │     └─ RED / YELLOW / GREEN State
        │
        ├── Threat Assessment
        │     ├─ Distance-based Risk
        │     ├─ Lane-based Risk
        │     ├─ Time-To-Collision
        │     └─ SAFE / WARNING / DANGER
        │
        └── HUD Rendering
              ├─ Title Bar
              ├─ Lane Overlay
              ├─ Object Boxes
              ├─ Distance + TTC Display
              ├─ Threat Level
              └─ Edge Preview

---

## 本项目对上游的改造（FCW rewrite）

> 基于 [Shamoel005/ADAS-System-](https://github.com/Shamoel005/ADAS-System-) 改造。
> 上游仓库未声明 LICENSE，本仓库仅作学习研究用途；如需商用请先联系原作者。

原始版本的碰撞预警用「TTC ≤ 6s / 3.2s / 1.7s」三档常数阈值，实测在真实行车记录仪视频里
几乎不触发（40 米外框高仅 26px，框高抖动直接把 TTC 估计打偏，19 米处报 11.1 秒），
只有「距离 < 9 米」的兜底在工作 —— 也就是快撞上才报警。

现在换成**制动距离模型**，阈值随接近速度自动缩放：

```
d_req(v, a) = v*t_react + v^2/(2a) + d_gap        # t_react=0.8s, d_gap=3m
WARN  = 1.5 x d_req(3.0 m/s^2)    该抬头看路、松油门
DECEL = 1.0 x d_req(3.0 m/s^2)    现在不点刹就来不及
BRAKE = 1.0 x d_req(8.0 m/s^2)    只剩全力刹这一条路
```

主要改动文件：

| 文件 | 作用 |
|---|---|
| `fcw.py` | 制动距离判据、三级状态机、邻道车压线告警（宏 `ENABLE_SIDE_CROSS_WARN`） |
| `tracker.py` | IoU 贪心跟踪 + 历史帧高序列，为接近速度估计提供数据 |
| `mux_audio.py` | 用 ffmpeg 把原片音轨混回渲染结果（`-c:v copy`，不重编码） |
| `main.py` | letterbox 预处理、CLI 参数、HUD 改版、`--audio` 音轨保留 |

其他关键修正：检测预处理由 `resize(640,640)` 改为 letterbox（远处漏检的主要成因）；
本车道判定由「像素重叠率」改为「归一化横向偏移 lat」（修邻道车误判）；
单侧丢线改用「边界 + 记忆车道宽 + 估计地平线」反推；车高按 car/truck/bus 分类取值。

### 快速开始

```bash
pip install -r requirements.txt

# 跑示例视频，输出带原始音轨的渲染结果
python main.py --source dashcam2.mp4 --save out.mp4 --audio --no-display

# 只看告警日志、不写视频（快）
python main.py --source dashcam2.mp4 --no-display
```

常用参数：`--scale 0.5` 降分辨率提速、`--start 60 --max-frames 300` 只跑一段、
`--no-side-warn` 关闭邻道压线告警、`--focal 700` 标定单目测距焦距。

注：`dashcam2.mp4` / `dashcam4.mp4` 是随仓库附带的短样例（来自上游仓库）；
较长的 `dashcam.mp4`、`dashcam1/3.mp4` 体积过大未纳入版本库，可自行从上游获取。
新生成的渲染视频被 `.gitignore` 排除。


---

## 香橙派 RK3566 NPU 加速运行（已在本机配置完成）

本机（`/proc/device-tree/model` 为 `Rockchip RK3566 OPi 3B`）已配置好 **RK3566 NPU INT8 推理**，并与 `adassys` 项目**共用同一个 Python 虚拟环境**：
`/home/orangepi/Desktop/adassys/.venv`（内含 `rknn-toolkit-lite2`、`opencv-python`、`numpy` 等，无需 PyTorch）。

### 一键运行
```bash
cd /home/orangepi/Desktop/visual_ADAS
./run_npu.sh                          # 默认 NPU 推理 + 桌面窗口 + 循环播放 dashcam2.mp4
```
也可以双击桌面快捷方式 **`visual_ADAS_NPU`**（首次双击若提示未信任，右键选“允许启动”）。
窗口按 **`q` 或 `Esc`** 退出，`P` 暂停，`S` 截图。

常用命令：
```bash
./run_npu.sh --no-display --max-frames 200 --no-log --save out_npu.mp4   # 无窗口导出视频
./run_npu.sh --yolo-interval 1                                           # 每帧都跑 NPU 检测
./run_npu.sh --source dashcam4.mp4 --loop                                # 换另一个样例视频
./run_npu.sh --backend yolo --model yolov8n.pt                           # CPU PyTorch 模式（需另装 torch/ultralytics）
```

### 实测性能（RK3566，NPU 600MHz，无 root 超频）
| 模式 | 单帧/检测耗时 | 端到端 FPS |
|---|---|---|
| CPU ONNX 完整模型（仅推理） | ~1550 ms | ~0.65 FPS（仅检测） |
| NPU INT8 全图直接转（未切检测头） | 精度错误不可用 | 不可用 |
| **NPU INT8 头部切分 + NumPy DFL（本项目默认）** | **NPU ~77ms + 解码 ~7ms** | **整流水线 ~11–13 FPS（每 2 帧检测一次）** |

### 关键适配说明
- **运行库版本兼容**：系统 `/usr/lib/librknnrt.so` 为 `1.4.0`（驱动 `0.9.6`），无法加载新版 `model version 6` 的 `.rknn` 模型。已将官方 `librknnrt.so 2.5.0` 放在用户目录 `~/.local/lib/rknn/librknnrt.so`，代码通过临时 `ctypes.CDLL` 路径重定向加载（先 hook 再 import `rknnlite`，`init_runtime` 后恢复），**无需 root、不修改系统库**。
- **RK3566 单核 NPU**：`init_runtime()` 不能传 `core_mask`（仅 RK3588/RK3576 支持）。
- **检测头切分**：完整 YOLOv8 单输出 `(1, 84, 8400)` 在 NPU 上会触发寄存器位宽超限（8400 > 8191）导致输出错误。按 Ultralytics 官方做法在 `model.22` 的 6 个检测头卷积处切分，NPU 只跑卷积，DFL 解码在 CPU 上只对超过置信度阈值的少量候选锚点用 NumPy 计算（约 7ms）。
- **重新转换模型**：如需从新的 `.pt` 重新生成模型，在装有 `rknn-toolkit2` 的环境里运行 `python convert_rknn.py`（构建产物在 `models/yolov8n_rk3566/`）。

---

详细命令行参数、功能开关与调用示例请参阅 [使用.md](./使用.md)。
