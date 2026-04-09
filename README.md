# 🚤 水上行为识别系统 — ROS2 C++ 版

基于 **YOLOv8 + 多模态大模型**的实时水上行为分析系统，采用 ROS2 框架。

## 系统架构

```
┌──────────────┐     ┌──────────────────┐     ┌───────────────────┐
│  视频输入源   │────▶│  YOLOv8 检测器    │────▶│  ByteTrack 跟踪器  │
│ topic/camera │     │  (ONNX Runtime)  │     │  (IoU 匹配)       │
│ video/rtsp   │     └──────────────────┘     └───────────────────┘
└──────────────┘                                        │
                                                        ▼
┌──────────────┐     ┌──────────────────┐     ┌───────────────────┐
│  ROS2 发布   │◀────│  关键帧提取器     │◀────│  帧缓冲区管理     │
│  结果/告警   │     │  (自适应padding)  │     │  (滑动窗口)       │
└──────────────┘     └────────┬─────────┘     └───────────────────┘
                              ▼
                     ┌──────────────────┐
                     │ 千问多模态 API    │
                     │ 行为分类         │
                     └──────────────────┘
```

## 可识别行为

| ID | 行为 | 严重等级 | 描述 |
|----|------|----------|------|
| 0 | 溺水 | 🔴 critical | 四肢无规律挣扎，有溺水风险 |
| 1 | 游泳 | 🟢 normal | 水中正常游泳 |
| 2 | 攀爬栏杆 | 🟠 warning | 攀爬或翻越栏杆 |
| 3 | 正常行走 | 🟢 normal | 岸上正常行走或站立 |
| 4 | 正在救援 | 🟢 normal | 水中人员抱住红色救生圈 |
| 5 | 在船上 | 🟢 normal | 人员在船上或开船 |

## 环境依赖

### 系统要求
- Ubuntu 22.04 / ROS2 Humble (推荐)
- 或 Ubuntu 24.04 / ROS2 Jazzy
- CMake ≥ 3.8, GCC ≥ 9

### 安装依赖

```bash
# ROS2 基础依赖
sudo apt install ros-${ROS_DISTRO}-cv-bridge ros-${ROS_DISTRO}-sensor-msgs \
  ros-${ROS_DISTRO}-std-msgs

# OpenCV
sudo apt install libopencv-dev

# libcurl + OpenSSL (用于 API 调用)
sudo apt install libcurl4-openssl-dev libssl-dev

# yaml-cpp
sudo apt install libyaml-cpp-dev

# nlohmann-json (JSON 解析)
sudo apt install nlohmann-json3-dev
```

### 安装 ONNX Runtime

```bash
# 下载 ONNX Runtime
wget https://github.com/microsoft/onnxruntime/releases/download/v1.17.1/onnxruntime-linux-x64-1.17.1.tgz
sudo mkdir -p /opt/onnxruntime
sudo tar xzf onnxruntime-linux-x64-1.17.1.tgz -C /opt/onnxruntime --strip-components=1

# 设置环境变量 (添加到 ~/.bashrc)
export ONNXRUNTIME_DIR=/opt/onnxruntime
```

### 模型转换

将 YOLOv8 PyTorch 模型转为 ONNX:

```bash
pip install ultralytics
python -c "
from ultralytics import YOLO
model = YOLO('yolov8n.pt')
model.export(format='onnx', imgsz=640, simplify=True)
"
# 生成 yolov8n.onnx，放到 config/ 或指定路径
```

## 编译

```bash
cd ~/ros2_ws
colcon build --packages-select water_behavior_recognition
source install/setup.bash
```

## 使用

### 方式一：订阅 ROS2 图像话题

```bash
# 启动相机 (需要相机驱动)
ros2 launch your_camera_driver camera.launch.py

# 启动行为识别 (默认订阅 /camera/image_raw)
ros2 run water_behavior_recognition behavior_recognition_node \
  --ros-args --params-file src/water_behavior_recognition/config/params.yaml
```

### 方式二：USB 摄像头直连

```bash
ros2 launch water_behavior_recognition behavior_recognition.launch.py \
  input_mode:=camera
```

### 方式三：视频文件

```bash
ros2 launch water_behavior_recognition behavior_recognition.launch.py \
  input_mode:=video video_path:=/path/to/video.mp4
```

### 方式四：RTSP 流

修改 `config/params.yaml` 中的 `rtsp_url`，然后:

```bash
ros2 launch water_behavior_recognition behavior_recognition.launch.py \
  input_mode:=rtsp
```

## ROS2 话题

### 发布

| 话题 | 类型 | 说明 |
|------|------|------|
| `~annotated_image` | `sensor_msgs/Image` | 带检测框的标注图像 |
| `~alerts` | `std_msgs/String` | 告警信息 (JSON) |
| `~behaviors` | `std_msgs/String` | 行为分析结果 (JSON) |

### 订阅

| 话题 | 类型 | 说明 |
|------|------|------|
| `/camera/image_raw` | `sensor_msgs/Image` | 输入图像 (topic 模式) |

## 参数说明

参见 [`config/params.yaml`](config/params.yaml) 中的详细注释。

## 与 Python 版本的主要差异

| 特性 | Python 版 | C++/ROS2 版 |
|------|-----------|-------------|
| YOLOv8 推理 | ultralytics | ONNX Runtime |
| 目标跟踪 | ultralytics 内置 ByteTrack | 自实现 ByteTrack |
| API 调用 | openai Python SDK | libcurl + nlohmann-json |
| 部署方式 | 独立脚本 | ROS2 节点 |
| 通信 | 直接函数调用 | ROS2 话题 (Pub/Sub) |
| 配置 | YAML + argparse | ROS2 参数系统 |

## 输出文件

```
output/
├── annotated/          # 带检测框 + 行为标签的帧
│   ├── frame_000001.jpg
│   └── ...
├── crops/              # 人体区域裁剪图
│   ├── frame000001_person0.jpg
│   └── ...
├── analysis_report.json  # 完整分析报告
└── alerts.json           # 告警记录
```

## License

MIT
