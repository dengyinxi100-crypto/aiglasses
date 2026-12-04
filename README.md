# AI Glasses 导盲设备系统

> **目标产物：单USB双目相机导盲设备** | 版本 2.0
> 双目立体视觉 + 多模态融合 + 语音导航一体化导盲解决方案

## 项目简介

本项目是一套面向视障人士的智能导盲设备软件系统。**默认使用单USB双目相机**（左右目各640x480，基线约120mm）作为主视觉输入，集成**双目立体校正**、**StereoSGBM深度图生成**、**3D重投影距离测量**，配合 YOLO 26s 目标检测、Y手部关键点检测、LK光流法、毫米波雷达、超声波传感器、IMU姿态估计，实现**七种运行模式**的全场景导盲覆盖。

> **v2.0 重大更新**：
>
> - 新增 **语音导航模式**（ASR → RoutePlanner → TTS 联动闭环）
> - 新增 **完整导航模式**（双目+多模态融合+超声波+IMU+光流联动）
> - 新增 **状态机导航模式**（NavigationMaster + IMU光流融合）
> - 修复 **11 个运行时隐患**（模型路径、音频映射、API密钥泄露、导入链断裂等）
> - 新增 **超声波避障模块**（模拟/树莓派双模式）
> - 统一环境变量管理（.env 配置）
> - 更新模型权重，采用MIT公开数据集，mAP@0.5达0.917，对噪声、动态模糊等鲁棒性明显提升

***

## ✨ 核心功能

| 功能              |  状态  | 技术方案                           |
| --------------- | :--: | ------------------------------ |
| 👀 **双目深度检测**   | ✅ 默认 | 立体校正 + SGBM + 3D重投影            |
| 🎯 **目标检测**     |   ✅  | YOLO 26s 双路检测 + 颜色识别             |
| 🧭 **盲道导航**     |   ✅  | YOLO分割 + LK光流 + Mask稳定化        |
| 🚦 **红绿灯检测**    |   ✅  | HSV + YOLO联合检测                 |
| 📡 **毫米波雷达**    |   ✅  | COM接口 + 距离/角度/速度               |
| 🔊 **超声波避障**    |   ✅  | 模拟/树莓派GPIO双模式                  |
| 🔄 **多模态融合**    |   ✅  | 摄像头 + 雷达 + 超声波 + IMU           |
| 🧠 **IMU姿态识别**  |   ✅  | 互补滤波 + ESP32 WebSocket         |
| 🔀 **IMU-光流融合** |   ✅  | 头部运动补偿 + 掩码稳定化                 |
| 🗺️ **路线规划**    |   ✅  | 高德地图API + Flask Web            |
| 🎤 **语音导航**     | ✅ 新增 | ASR → LLM → RoutePlanner → TTS |
| 🔍 **物体寻觅**     |   ✅  | YOLOv8 Pose手部关键点               |
| 💧 **水坑检测**     |   ✅  | HSV反光 + 玻璃误识别过滤                |

***

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置环境变量

```bash
# 复制环境变量模板
cp .env.example .env
# 编辑 .env 填入API密钥
```

### 3. 启动系统

```bash
# 默认：双目深度检测模式
python main.py

# 完整导航（多模态融合）
python main.py --mode full_nav

# 语音指令 → 路线规划
python main.py --mode voice_plan

# 状态机导航
python main.py --mode nav_master

# Web导航服务
python main.py --mode navigation

# 单目检测
python main.py --mode detection

# WebSocket服务
python main.py --mode websocket
```

***

## 🏗️ 项目结构

```
e:\AIglasses\
├── main.py                          # 主入口（7种运行模式）
├── .env.example                     # 环境变量模板
├── requirements.txt                 # Python依赖
├── setup.py                         # pip安装配置
│
├── src/                             # 核心源代码
│   ├── detector/                    # 目标检测模块
│   │   ├── yolo_detector.py          # YOLO检测器
│   │   ├── stereo_camera.py          # 双目相机（标定+校正+3D）
│   │   └── stereo_detector.py        # 双目视觉检测器
│   ├── detection/                   # 高级检测模块
│   │   ├── traffictlight_detection.py # 红绿灯检测
│   │   ├── obstacle_detector_client.py# 障碍物检测
│   │   ├── mmwave_radar.py           # 毫米波雷达
│   │   ├── multimodal_fusion.py      # 多模态融合
│   │   ├── ultrasonic_detector.py    # 超声波避障 [v2.0 新增]
│   │   ├── yolomedia.py              # MediaPipe手部追踪（备用）
│   │   └── yolomedia_yolo.py         # YOLOv8 Pose手部追踪
│   ├── navigation/                  # 导航模块
│   │   ├── navigation_master.py      # 导航状态机
│   │   ├── workflow_blindpath.py     # 盲道导航工作流
│   │   ├── workflow_crossstreet.py   # 过街导航工作流
│   │   ├── map_api.py               # 高德地图API
│   │   ├── route_planner.py          # 路线规划器
│   │   ├── web_navigation.py         # Flask Web服务
│   │   ├── voice_navigator.py        # 语音导航器 [v2.0 新增]
│   │   └── imu_flow_fusion.py        # IMU-光流融合
│   ├── audio/                       # 音频模块
│   │   ├── audio_player.py           # 预录音频播放
│   │   ├── asr_core.py               # 阿里ASR语音识别
│   │   └── audio_stream.py           # 音频流广播
│   ├── utils/                       # 工具模块
│   │   ├── tts_engine.py             # TTS语音合成
│   │   ├── imu_processor.py          # IMU姿态处理器
│   │   ├── color_detector.py         # HSV颜色检测
│   │   ├── entity_tracker.py         # 实体去重追踪
│   │   ├── bridge_io.py              # 帧缓冲桥接
│   │   ├── omni_client.py            # 千问多模态对话
│   │   └── qwen_extractor.py         # 千问信息提取
│   ├── websocket/                   # WebSocket模块
│   │   └── imu_parser.py             # IMU数据解析
│   └── config/                      # 配置模块
│       └── detector_config.py        # 检测器配置
│
├── assets/                          # 资源文件
│   ├── music/                       # 方向提示音频 (50+)
│   └── voice/                       # 导航语音库 (80+)
├── model/                           # YOLO模型 (10个)
├── static/templates/                # Web界面
└── iterations/                      # 历史迭代代码 (20+)
```

***

## 📡 运行模式详解

### 模式1：双目深度检测（默认）

```bash
python main.py
```

- 单USB双目相机输入 → 立体校正 → SGBM深度图
- 左右目同时YOLO检测 → 3D距离估算 → 语音播报
- 双窗口：检测画面 + 彩色深度图

### 模式2：完整导航 `full_nav`

```bash
python main.py --mode full_nav
```

- **双目检测** + **多模态融合** + **超声波避障** + **IMU光流** 四重联动
- 障碍物距离播报支持四种数据源交叉验证
- 可视化叠加IMU运动补偿指示

### 模式3：语音导航 `voice_plan`

```bash
python main.py --mode voice_plan
```

- 输入"导航到北京西站" → ASR识别 → 千问提取 → RoutePlanner规划 → TTS播报
- 无API密钥时自动进入**演示模式**（模拟路线规划）
- 支持"搜索附近餐厅"、"天安门在哪"等指令

### 模式4：状态机导航 `nav_master`

```bash
python main.py --mode nav_master
```

- NavigationMaster状态机：IDLE → BLINDPATH → CROSSING
- IMU光流融合稳定盲道掩码
- 实时显示当前状态和IMU补偿指示

### 模式5：Web导航服务 `navigation`

```bash
python main.py --mode navigation
```

- Flask Web服务，访问 <http://localhost:5000>
- 可视化路线规划 + POI搜索

### 模式6/7：单目检测 / WebSocket

```bash
python main.py --mode detection     # 单目YOLO + 语音播报
python main.py --mode websocket     # ESP32视频推流
```

***

## 🧠 语音导航模块架构

```
用户语音输入
    ↓
ASR语音识别 (阿里DashScope)
    ↓
千问信息提取 (qwen_extractor)
    ↓
RoutePlanner路线规划 (高德API)
    ↓
TTS语音反馈 (pyttsx3)
    ↓
用户听到导航播报
```

***

## 🔧 配置说明

```python
# src/config/detector_config.py
MODEL_PATH = os.path.join(_PROJECT_ROOT, "rod_yolo26s_aug", "weights", "best.pt")

STEREO_CONFIG = {
    "cam_id": 0,
    "resolution": (1280, 480),
    "confidence": 0.3,
    "image_size": 480,
    "speak_interval": 1.5,
    "show": True,
    "use_rectify": True,  # 立体校正（启用获得3D距离）
}
```

### 环境变量 (.env)

```bash
DASHSCOPE_API_KEY=xxx    # 阿里云API (ASR/LLM)
AMAP_API_KEY=xxx         # 高德地图API (路线规划)
AIGLASS_DEVICE=cuda:0    # 推理设备
```

***

## 📊 模块验证状态

| 模块                     |  状态 |
| ---------------------- | :-: |
| StereoCamera + 3D重投影   |  ✅  |
| StereoDetector 双路YOLO  |  ✅  |
| YOLOv8 Pose 手部追踪       |  ✅  |
| MultimodalFusion 多模态融合 |  ✅  |
| MMWaveRadar 毫米波        |  ✅  |
| UltrasonicDetector 超声波 |  ✅  |
| NavigationMaster 状态机   |  ✅  |
| IMUFlowFusion IMU光流    |  ✅  |
| VoiceNavigator 语音导航    |  ✅  |
| RoutePlanner 路线规划      |  ✅  |
| AudioSystem 音频系统       |  ✅  |
| TTS Engine 语音合成        |  ✅  |
| IMUProcessor 姿态识别      |  ✅  |
| IMUParser 数据解析         |  ✅  |
| Flask Web Navigation   |  ✅  |
| WebSocket Server       |  ✅  |
| BridgeIO 帧缓冲           |  ✅  |

**全部 17 模块通过** ✅

***

## v2.0 更新日志

### 修复的问题

- [x] `MODEL_PATH` 路径错误 (`models/`→`model/`)
- [x] `yolomedia.py` bridge\_io 模块未导入 (NameError)
- [x] `yolomedia.py` 音频文件映射错误 (英文→中文文件名)
- [x] `yolomedia.py` / `yolomedia_yolo.py` / `yoloe_backend.py` / `trafficlight_detection.py` 模型路径回退
- [x] `requirements.txt` 缺少 `flask` 和 `pyserial`
- [x] API Key 硬编码 → 环境变量管理
- [x] 绝对导入 → 相对导入统一
- [x] `setup.py` 入口点配置错误
- [x] `audio_player.py` 裸导入 `sync_recorder`
- [x] `omni_client.py` 空API Key时模块级初始化崩溃
- [x] `main.py` 忽略命令行参数
- [x] `src/__init__.py` 缺失

### 新增功能

- [x] `src/detection/ultrasonic_detector.py` - 超声波避障模块
- [x] `src/navigation/voice_navigator.py` - ASR+RoutePlanner+TTS语音导航
- [x] `main.py` 7种运行模式（含3种新导航模式）
- [x] `.env.example` 环境变量模板
- [x] `src/__init__.py` / `src/config/__init__.py` 包导出

***

## 致谢

本项目参考且基于 [OpenAIglasses\_for\_Navigation](https://github.com/AI-FanGe/OpenAIglasses_for_Navigation) （GitHub开源）进行模块、算法、识别优化而来，同时提出更高效解决方案，在此感谢原作者的贡献。

技术栈：

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- [OpenCV](https://opencv.org/)
- [高德地图API](https://lbs.amap.com/)
- [阿里云 DashScope](https://dashscope.aliyun.com/)

