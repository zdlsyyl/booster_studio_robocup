# 视觉模块 (Vision Module) 说明文档

## 1. 概述

视觉模块是 RoboCup 机器人足球系统的核心感知组件，基于 ROS2 框架构建。它使用 YOLOv8 深度学习模型（通过 NVIDIA TensorRT 加速，或 ONNX Runtime 作为 CPU 回退方案）完成目标检测和场地线条分割，并利用深度相机和点云处理技术估计目标在机器人坐标系中的三维位置。

- **包名**: `vision`
- **节点名**: `vision_node`
- **版本**: 1.0.0
- **编程语言**: C++17, CUDA
- **推理框架**: TensorRT (GPU) / ONNX Runtime (CPU)

---

## 2. 系统架构

```
┌──────────────────────────────────────────────────────────────────────┐
│                          VisionNode (ROS2 Node)                       │
│                                                                       │
│  ┌──────────────────┐    ┌───────────────────────────────────────┐   │
│  │   DataSyncer ×2  │    │          Processing Pipeline           │   │
│  │  (det + seg)     │    │                                       │   │
│  │                  │    │  ┌─────────────┐  ┌────────────────┐  │   │
│  │  时间戳对齐:     │    │  │ YOLOv8      │  │ YOLOv8         │  │   │
│  │  Color+Depth+    │───▶│  │ Detector    │  │ Segmentor      │  │   │
│  │  Pose            │    │  │ (目标检测)   │  │ (场地线分割)    │  │   │
│  └──────────────────┘    │  └──────┬──────┘  └───────┬────────┘  │   │
│                           │         │                  │           │   │
│                           │  ┌──────▼──────────────────▼──────┐   │   │
│                           │  │       PoseEstimator 系列        │   │   │
│                           │  │  ┌──────────┐ ┌─────────────┐  │   │   │
│                           │  │  │ Ball     │ │ HumanLike   │  │   │   │
│                           │  │  │ Estimator│ │ Estimator   │  │   │   │
│                           │  │  ├──────────┤ ├─────────────┤  │   │   │
│                           │  │  │ FieldMrkr│ │ Default     │  │   │   │
│                           │  │  │ Estimator│ │ Estimator   │  │   │   │
│                           │  │  └──────────┘ └─────────────┘  │   │   │
│                           │  └──────────────┬─────────────────┘   │   │
│                           │                 │                      │   │
│                           │  ┌──────────────▼─────────────────┐   │   │
│                           │  │     ColorClassifier (HSV)      │   │   │
│                           │  │     对手球衣颜色分类             │   │   │
│                           │  └──────────────┬─────────────────┘   │   │
│                           │                 │                      │   │
│                           │  ┌──────────────▼─────────────────┐   │   │
│                           │  │        DataLogger (异步)       │   │   │
│                           │  │     保存Color/Depth/Pose数据    │   │   │
│                           │  └────────────────────────────────┘   │   │
│                           └───────────────────────────────────────┘   │
│                                                    │                  │
│                                     ROS2 Publishers (输出)            │
└──────────────────────────────────────────────────────────────────────┘
```

### 2.1 核心类及职责

| 类名 | 文件位置 | 职责 |
|------|----------|------|
| `VisionNode` | `vision_node.h/cpp` | 主 ROS2 节点，协调所有子模块，管理订阅/发布 |
| `YoloV8Detector` | `model/detector.h` | YOLOv8 目标检测模型抽象基类 |
| `YoloV8Segmentor` | `model/segmentor.h` | YOLOv8 语义分割模型抽象基类 |
| `DataSyncer` | `base/data_syncer.hpp/cpp` | 按时间戳同步彩色图、深度图、位姿数据 |
| `PoseEstimator` | `pose_estimator/pose_estimator.h/cpp` | 2D 检测框 → 3D 位姿估计（基类） |
| `BallPoseEstimator` | 同上 | 球的 3D 位姿：球面拟合 |
| `HumanLikePoseEstimator` | 同上 | 人形/门柱的 3D 位姿：平面拟合 |
| `FieldMarkerPoseEstimator` | 同上 | 场地标志点的 3D 位姿：中心精修 |
| `ColorClassifier` | `color_classifier.hpp` | 基于 HSV 的对手球衣颜色分类 |
| `DataLogger` | `base/data_logger.hpp` | 异步线程安全的数据记录器 |
| `Intrinsics` | `base/intrin.h/cpp` | 相机内参（投影/反投影/去畸变） |
| `Pose` | `base/pose.h/cpp` | 4×4 变换矩阵封装，支持旋转平移操作 |

---

## 3. 输入 (ROS2 Subscriptions)

### 3.1 传感器数据输入

| Topic | 消息类型 | 说明 | 必需 |
|-------|----------|------|------|
| `color_topic` (可配置) | `sensor_msgs/Image` 或 `CompressedImage` | RGB/BGR 彩色图像，主传感器输入 | ✅ |
| `depth_topic` (可配置) | `sensor_msgs/Image` 或 `CompressedImage` | 16位或32位浮点深度图 (mm/m) | ❌ (可选) |
| `intrin_topic` (可配置) | `sensor_msgs/CameraInfo` | 相机内参，可动态更新 | ✅ |

**默认 topic 配置** (来自 `config/vision.yaml`)：

| 相机 | color_topic | depth_topic | intrin_topic |
|------|-------------|-------------|--------------|
| D-Robotics | `/boostercamera/head/rgb` | `/boostercamera/head/depth` | `/boostercamera/head/rgb/camera_info` |
| Orbbec | `/camera/color/image_raw` | `/camera/depth/image_raw` | `/camera/color/camera_info` |
| RealSense | `/camera/camera/color/image_raw` | `/camera/camera/aligned_depth_to_color/image_raw` | `/camera/camera/color/camera_info` |
| ZED | `/zed/zed_node/left/image_rect_color` | `/zed/zed_node/depth/depth_registered` | `/zed/zed_node/left/camera_info` |
| 仿真 | `/camera/robot0_rgbd_camera/rgb/image_compressed` | `/camera/robot0_rgbd_camera/depth/image_raw` | `/camera/robot0_rgbd_camera/rgb/camera_info` |

### 3.2 机器人位姿输入

| Topic | 消息类型 | 说明 | 模式 |
|-------|----------|------|------|
| `/head_pose` | `geometry_msgs/Pose` | 机器人头部在 odom 系下的位姿 | 在线模式 |
| `/booster_soccer/t_head2base` | `geometry_msgs/TransformStamped` | 头部到基座的坐标变换 | 离线模式 |

### 3.3 标定/参数输入

| Topic | 消息类型 | 说明 |
|-------|----------|------|
| `/booster_soccer/cal_param` | `vision_interface/CalParam` | Pitch/Yaw/Z 补偿参数，用于在线微调 |

---

## 4. 输出 (ROS2 Publishers)

### 4.1 目标检测结果

**Topic**: `/booster_soccer/detection[/{robot_name}]`

**消息类型**: `vision_interface/Detections`

```
std_msgs/Header header               # 时间戳与帧ID
DetectedObject[] detected_objects    # 检测到的目标列表
float32[] corner_pos                 # 图像四角在地面的投影坐标 [x0,y0, x1,y1, x2,y2, x3,y3, x_center,y_center]
```

每个 `DetectedObject` 包含：

| 字段 | 类型 | 说明 |
|------|------|------|
| `label` | string | 类别名称: Ball, Goalpost, Person, LCross, TCross, XCross, PenaltyPoint, Opponent, BRMarker |
| `color` | string | 对手球衣颜色: "red", "blue", "None" (仅Opponent生效) |
| `confidence` | float64 | 检测置信度 (0-100) |
| `xmin, ymin, xmax, ymax` | int64 | 边界框像素坐标 |
| `position` | float32[3] | 基于深度图的三维位置 (x, y, z)，机器人坐标系 |
| `position_projection` | float32[3] | 基于射线-地面交点的三维位置，机器人坐标系 |
| `received_pos` | float32[6] | 接收时刻的头部位姿 (x,y,z, roll°, pitch°, yaw°) |

**坐标系**: 机器人基座坐标系 (x前, y左, z上)

### 4.2 场地线分割结果

**Topic**: `/booster_soccer/line_segments[/{robot_name}]`

**消息类型**: `vision_interface/LineSegments`

```
std_msgs/Header header
float32[] coordinates       # 3D线段端点 (交替排列: x1,y1,x2,y2)，机器人坐标系
float32[] coordinates_uv    # 2D线段端点 (交替排列: u1,v1,u2,v2)，像素坐标系
```

### 4.3 球的位置

**Topic**: `/booster_soccer/ball[/{robot_name}]`

**消息类型**: `vision_interface/Ball`

```
std_msgs/Header header
float64 x, y                # 球在机器人坐标系中的位置
float64 confidence          # 置信度
```

### 4.4 头部变换发布 (仅在线模式)

**Topic**: `/booster_soccer/t_head2base[/{robot_name}]`

**消息类型**: `geometry_msgs/TransformStamped`

---

## 5. 处理流程详解

### 5.1 目标检测管线 (ProcessData)

```
Color Image (ROS Msg)
    │
    ▼
[1] 图像解码 (JPEG→BGR 或 raw→BGR)
    │
    ▼
[2] DataSyncer: 时间戳对齐
    ├── 在 Depth Buffer (最近30帧) 中找最近深度图
    └── 在 Pose Buffer (最近500帧) 中找最近位姿
    │
    ▼
[3] 坐标系计算
    p_eye2base = p_head2base × p_headprime2head × p_eye2head
    其中:
      p_head2base: 头部→基座 (来自 /head_pose)
      p_headprime2head: 补偿修正 (pitch/yaw/z_compensation)
      p_eye2head: 相机外参 (眼睛→头部, 来自配置文件)
    │
    ▼
[4] YOLOv8 Detector 推理
    输入: BGR 图像
    输出: DetectionRes[] (bbox, class_id, class_name, confidence)
    │
    ▼
[5] 后处理过滤 (可选)
    ├── 按类别置信度阈值过滤 (confidence_map_)
    └── 单球假设: 仅保留置信度最高的 Ball
    │
    ▼
[6] 逐目标 3D 位姿估计
    ├── 选择 PoseEstimator (按类别)
    │   ├── Ball     → BallPoseEstimator
    │   ├── Person/Opponent/Goalpost → HumanLikePoseEstimator
    │   ├── *Cross/PenaltyPoint → FieldMarkerPoseEstimator
    │   └── 其他     → Default PoseEstimator
    │
    ├── EstimateByColor(): 2D→3D 投影
    │   └── 射线-地面交点法 (假设z=0平面)
    │
    ├── EstimateByDepth(): 点云3D精修
    │   ├── Ball: 点云→降采样→聚类→球面拟合
    │   ├── HumanLike: 点云→降采样→去噪→平面拟合→射线-平面交点
    │   └── FieldMarker: Harris角点→HoughLines→线段合并→交点→中心精修
    │
    └── 对手颜色分类 (仅 Opponent):
        └── 裁剪 bbox → HSV → 红/蓝/绿 像素统计 → 判定颜色
    │
    ▼
[7] 发布 Detections 消息 (/booster_soccer/detection)
    └── 附带图像四角地面投影 (corner_pos)
```

### 5.2 场地线分割管线 (ProcessSegmentationData)

```
Color Image (ROS Msg)
    │
    ▼
[1] 图像解码 + DataSyncer 时间对齐
    │
    ▼
[2] YOLOv8 Segmentor 推理
    输入: BGR 图像
    输出: SegmentationRes[] (mask, contour, bbox, class_id)
    │
    ▼
[3] FitFieldLineSegments()
    ├── 对每个分割轮廓:
    │   ├── 2D轮廓点 → 3D投影 (射线-地面交点)
    │   ├── 面积过滤 (< area_threshold 跳过)
    │   ├── 3D RANSAC 直线拟合 (距离阈值 0.07m, 最大迭代100次)
    │   └── 内点率过滤 (< 25% 跳过)
    │
    └── 返回 FieldLineSegment[] (端点3D + 端点2D)
    │
    ▼
[4] 发布 LineSegments 消息 (/booster_soccer/line_segments)
```

### 5.3 位姿估计策略对比

| 估计器 | 适用类别 | ByColor 方法 | ByDepth 方法 |
|--------|----------|-------------|-------------|
| Default | 通用 | bbox中心 → 射线-地面交点 | 返回 Pose() |
| Ball | Ball | bbox底边中点 → 射线-地面交点 | 点云→体素降采样→欧氏聚类→球面RANSAC拟合 |
| HumanLike | Person, Opponent, Goalpost | bbox底边中点 → 射线-地面交点 | 点云→降采样→统计去噪→平面RANSAC拟合→射线-平面交点 |
| FieldMarker | LCross, TCross, XCross, PenaltyPoint | bbox中心 → 射线-地面交点 (可选refine: 线段提取→合并→交点→中心精修) | 继承默认 |

---

## 6. 模型详情

### 6.1 检测模型

| 模型文件 | 精度框架 | 用途 |
|----------|----------|------|
| `best_digua_second_10.3.engine` | TensorRT (Orin) | 默认检测模型 |
| `best_digua_10.3.engine` | TensorRT (Orin) | 备选检测模型 |
| `best_digua_1223_10.3.engine` | TensorRT (Orin) | 备选检测模型 |
| `k1_realsense_10.3.engine` | TensorRT (Orin) | K1+RealSense 检测模型 |
| `sim_data_det_0126.onnx` | ONNX Runtime | 仿真用检测模型 (CPU) |

**检测类别** (9类):
`Ball`, `Goalpost`, `Person`, `LCross`, `TCross`, `XCross`, `PenaltyPoint`, `Opponent`, `BRMarker`

**默认参数**:
- 置信度阈值: 0.2 (可逐类配置)
- NMS 阈值: 0.4

### 6.2 分割模型

| 模型文件 | 精度框架 | 用途 |
|----------|----------|------|
| `best_seg_orin_10.3.engine` | TensorRT (Orin) | 默认场地线分割模型 |
| `sim_data_seg_0126.onnx` | ONNX Runtime | 仿真用分割模型 (CPU) |

**默认参数**:
- 置信度阈值: 0.3
- NMS 阈值: 0.9

### 6.3 模型构建

- TensorRT 引擎通过 `scripts/model/gen_wts.py` (PyTorch权重→.wts) → `scripts/model/build_engine.sh` (→.engine) 构建
- ONNX 模型可直接通过 `onnxruntime` 加载
- CMake 编译时通过 `-DNO_CUDA=ON` 切换 ONNX 模式

---

## 7. 配置说明

配置文件位于 `config/vision.yaml`，关键配置项：

### 7.1 相机配置 (camera)

```yaml
camera:
  color_topic: "/boostercamera/head/rgb"     # 彩色图 topic
  depth_topic: "/boostercamera/head/depth"    # 深度图 topic
  intrin_topic: "/boostercamera/head/rgb/camera_info"  # 相机信息 topic
  intrin:                                     # 相机内参 (也可从 topic 动态获取)
    fx: 206.445511
    fy: 206.445511
    cx: 224.958221
    cy: 242.717239
    distortion_model: 0                       # 0=None, 1=BrownConrady, 2=InverseBrownConrady
    distortion_coeffs: []
  extrin: [...]                               # 4×4 相机到头部的变换矩阵 (eye→head)
  pitch_compensation: 0                       # pitch补偿 (度)
  yaw_compensation: 0                         # yaw补偿 (度)
  z_compensation: 0                           # z补偿 (米)
```

### 7.2 检测模型配置 (detection_model)

```yaml
detection_model:
  model_path: ./src/vision/model/best_digua_second_10.3.engine
  confidence_threshold: 0.2                   # 默认置信度阈值
  nms_threshold: 0.4                          # NMS 阈值
  classnames: [Ball, Goalpost, Person, LCross, TCross, XCross, PenaltyPoint, Opponent, BRMarker]
  post_process:
    single_ball_assumption: false             # 是否只保留一个球
    confidence_thresholds:                    # 逐类置信度阈值
      Ball: 0.2
      Goalpost: 0.2
      Person: 0.2
      LCross: 0.1
      TCross: 0.1
      XCross: 0.1
      PenaltyPoint: 0.1
      Opponent: 0.5
      BRMarker: 0.2
```

### 7.3 位姿估计器配置

```yaml
ball_pose_estimator:                          # 球的3D位姿估计
  use_depth: false
  radius: 0.109                               # 球半径 (米)
  down_sample_leaf_size: 0.01                 # 体素降采样尺寸
  cluster_distance_threshold: 0.01            # 聚类距离阈值
  fitting_distance_threshold: 0.01            # 球面拟合距离阈值
  minimum_cluster_size: 150                   # 最小聚类点数
  filter_distance: 1.2                        # 深度过滤距离 (米)
  check_ball_height: true                     # 是否检查高度

human_like_pose_estimator:                    # 人形目标的3D位姿估计
  use_depth: false
  down_sample_leaf_size: 0.01
  fitting_distance_threshold: 0.01
  statistic_outlier_multiplier: 0.01

field_marker_pose_estimator:                  # 场地标志点的3D位姿估计
  refine: false                               # 是否启用中心精修
  line_segment_area_threshold: 75             # 线段分割面积阈值
```

---

## 8. 关键技术细节

### 8.1 时间戳同步策略

`DataSyncer` 维护两个环形缓冲区:
- **Depth Buffer**: 最近 30 帧深度图
- **Pose Buffer**: 最近 500 帧位姿

当彩色帧到达时，在缓冲区中查找时间戳最接近的深度图和位姿数据进行匹配。若时间差超过 40ms 会输出警告。

### 8.2 数据记录策略

`DataLogger` 使用独立的日志线程 + 任务队列，异步写入文件避免阻塞主流程:
- 保存内容: 彩色图 (`.jpg`), 深度图 (`.png`), 位姿 (`.yaml`)
- 保存路径: `$HOME/Workspace/vision_log/<时间戳>/`
- 非静止过滤: 仅在机器人移动超过阈值（角度>1.5° 或 位移>0.05m）时保存
- 帧率控制: 可通过 `save_fps` 参数控制每秒保存帧数

### 8.3 动态内参更新

视觉节点在启动时订阅 `CameraInfo` topic，收到 5 条稳定的内参消息后自动取消订阅以节省资源。内参变化时，所有 PoseEstimator 会用新内参重新创建。

### 8.4 多机器人支持

通过 `robot_name` 参数，所有 topic 会自动添加命名空间后缀 `/robot_name`，支持多机器人同时运行。

### 8.5 射线-地面交点法 (核心投影算法)

```
已知: 相机外参 p_eye2base, 像素坐标 (u,v), 相机内参 intr
1. 反投影: 像素坐标 → 归一化相机坐标 (方向向量)
2. 将方向向量变换到基座坐标系 (乘以旋转矩阵)
3. 求与 z=0 平面的交点:
   scale = -trans_z / ray_z
   position = trans + scale * ray
```

---

## 9. 启动方式

### 9.1 Launch 文件 (launch/launch.py)

```bash
# 基本启动
ros2 launch vision launch.py

# 带参数启动
ros2 launch vision launch.py \
  show_det:=true \           # 显示检测结果窗口
  show_seg:=true \           # 显示分割结果窗口
  save_data:=true \          # 保存数据
  save_fps:=2 \              # 每秒保存帧数
  offline_mode:=false \      # 离线模式
  sim:=false \               # 仿真时间
  color_topic:=/my/color \   # 覆盖彩色图 topic
  detection_model_path:=/path/to/model.engine  # 覆盖模型路径
```

### 9.2 可执行文件直接运行

```bash
./vision_node <config_template.yaml> [config_override.yaml]
```

---

## 10. 依赖关系

### 10.1 系统依赖

| 依赖 | 版本要求 | 用途 |
|------|----------|------|
| ROS2 (rclcpp) | Humble+ | 框架 |
| OpenCV | 4.5+ | 图像处理 |
| PCL | - | 点云处理 (球面/平面拟合) |
| yaml-cpp | - | 配置文件解析 |
| CUDA + TensorRT | - | GPU 推理加速 (可选, 通过 NO_CUDA=OFF) |
| ONNX Runtime | - | CPU 推理回退 (可选, 通过 NO_CUDA=ON) |

### 10.2 ROS2 接口包

- `std_msgs`, `sensor_msgs`, `geometry_msgs`, `builtin_interfaces`
- `image_transport` (支持 raw 和 compressed 图像传输)
- `vision_interface` (自定义消息包)

---

## 11. 数据流总览图

```
                    ┌─────────────────────┐
                    │   相机 (RGB-D)       │
                    │ RealSense/Orbbec/   │
                    │ ZED/D-Robotics      │
                    └───┬───────┬─────┬───┘
            color       │ depth │     │ camera_info
                        │       │     │
    ┌───────────────────┼───────┼─────┼──────────────────────┐
    │                   ▼       ▼     ▼                       │
    │  ┌──────────────────────────────────────────────┐      │
    │  │              VisionNode                       │      │
    │  │                                               │      │
    │  │  ColorCallback ──▶ DataSyncer ──▶ ProcessData │      │
    │  │       │                                    │   │      │
    │  │       ├──▶ YOLOv8Detector ──▶ Detections   │   │      │
    │  │       ├──▶ PoseEstimator ──▶ 3D Position   │   │      │
    │  │       └──▶ ColorClassifier ──▶ Jersey Color │   │      │
    │  │                                               │      │
    │  │  SegCallback ──▶ YOLOv8Segmentor ──▶ Lines   │      │
    │  │                                               │      │
    │  └──────────────────────────────────────────────┘      │
    │         │                    │                │         │
    └─────────┼────────────────────┼────────────────┼─────────┘
              ▼                    ▼                ▼
    /booster_soccer/     /booster_soccer/   /booster_soccer/
       detection          line_segments         ball
              │                    │                │
              └────────────────────┼────────────────┘
                                   │
                                   ▼
                    ┌─────────────────────────┐
                    │   Brain (决策模块)       │
                    │   使用检测结果做决策      │
                    └─────────────────────────┘
```

---

## 12. 文件结构

```
src/vision/
├── CMakeLists.txt                          # 顶层 CMake
├── package.xml                             # ROS2 包描述
├── VISION_MODULE_DOC.md                    # 本文档
├── config/
│   ├── vision.yaml                         # 主配置文件
│   └── field.yaml                          # 场地标志点地图坐标
├── launch/
│   └── launch.py                           # ROS2 launch 文件
├── model/                                  # 模型文件 (.engine, .onnx)
├── scripts/
│   ├── install_onnxruntime.sh              # ONNX Runtime 安装脚本
│   └── model/                              # 模型构建脚本
├── include/booster_vision/
│   ├── vision_node.h                       # VisionNode 头文件
│   ├── img_bridge.h                        # ROS Image ↔ cv::Mat 转换
│   ├── color_classifier.hpp                # HSV 颜色分类器
│   ├── base/
│   │   ├── intrin.h                        # 相机内参
│   │   ├── pose.h                          # 4×4 位姿变换
│   │   ├── data_syncer.hpp                 # 时间戳同步器
│   │   ├── data_logger.hpp                 # 异步数据记录器
│   │   ├── pointcloud_process.h            # 点云处理函数
│   │   └── misc_utils.hpp                  # 工具函数
│   ├── model/
│   │   ├── data_types.h                    # DetectionRes, SegmentationRes
│   │   ├── detector.h                      # YOLOv8 检测器基类
│   │   ├── segmentor.h                     # YOLOv8 分割器基类
│   │   ├── onnx/                           # ONNX Runtime 实现
│   │   └── trt/                            # TensorRT 实现
│   ├── pose_estimator/
│   │   ├── pose_estimator.h                # 位姿估计器 (Ball/HumanLike/FieldMarker)
│   │   └── hungarian_matching.hpp          # 匈牙利匹配算法
│   └── calibration/                        # 标定相关
└── src/
    ├── main.cpp                            # 入口函数
    ├── vision_node.cpp                     # VisionNode 实现
    ├── img_bridge.cpp                      # 图像转换实现
    ├── base/
    ├── model/
    │   ├── onnx/                           # ONNX 实现
    │   └── trt/                            # TensorRT 实现 + CUDA kernel
    ├── pose_estimator/
    │   └── pose_estimator.cpp              # 位姿估计器实现
    └── calibration/                        # 标定实现
```
