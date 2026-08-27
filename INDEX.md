# AI Glasses 导盲设备 — 项目介绍与索引

> 目标产物：**单 USB 双目相机导盲设备**
> 系统通过双目视觉深度估计 + YOLO 目标检测 + 多传感器融合（超声波/毫米波/IMU），为视障人士提供实时障碍播报、盲道导航、过街辅助与物品寻取等功能。

---

## 1. 项目概述

| 项目 | 说明 |
| --- | --- |
| 运行环境 | Python 3.13（`venv/` 虚拟环境，含 ultralytics / torch / opencv / flask / fastapi 等） |
| 主检测模型 | `rod_yolo26s_aug/weights/best.pt`（YOLO26s，detect 任务，ROD 路况数据集训练） |
| 核心入口 | `main.py`（多模式 CLI 入口）、`app_main.py`（WebSocket 服务） |
| 主要依赖 | 见 [`requirements.txt`](requirements.txt)、[`setup.py`](setup.py) |
| 环境配置 | 复制 `.env.example` 为 `.env` 并填入 DashScope / 高德地图 API Key |

### 目录结构总览

```
AIglasses/
├── main.py                  # 主入口（双目/检测/导航/语音/Web 多模式）
├── app_main.py              # FastAPI WebSocket 服务（ESP32 视频推流）
├── requirements.txt / setup.py / .env.example
├── README.md / EVALUATION.md
├── INDEX.md                 # 本文件：项目介绍与索引
├── src/                     # ★ 核心源码包
│   ├── config/              #   全局配置（模型路径/推理参数）
│   ├── detector/            #   双目检测器 / 单目检测器 / 相机
│   ├── detection/           #   多模态融合 / 红绿灯 / YOLOE / 找物流程
│   ├── navigation/          #   导航工作流（盲道/过街）+ 路线规划 + 地图
│   ├── audio/               #   语音播报 / ASR 识别 / 音频流
│   ├── utils/               #   TTS / 颜色 / 实体追踪 / 融合日志 / 桥接
│   └── websocket/           #   IMU 数据解析
├── iterations/              # 历史迭代实验脚本（开发记录，见 §7）
├── tests/                   # 自动化测试（融合决策逻辑，14 场景全过）
├── model/                   # 预训练权重（分割/姿态/YOLOE 等任务使用）
├── rod_yolo26s_aug/         # ★ ROD 数据集训练产物 + 主模型 best.pt
├── data/                    # 训练/验证数据集（含 VOC2006 解压数据）
├── data2/                   # 小型测试数据集
├── assets/                  # 语音提示音（music/voice）与手部模型
├── static/ + templates/     # Web 可视化前端（vision.css/js 等）
├── docs/                    # 结题报告等文档
├── logs/                    # 融合日志与测试报告
├── runs/ + yolov8-training/ # YOLO 训练输出
└── radar_camera_results/    # 雷达+相机实验结果
```

---

## 2. 快速开始

```bash
# 1. 激活虚拟环境（Windows）
venv\Scripts\activate

# 2. 安装依赖（首次）
pip install -r requirements.txt

# 3. 配置密钥
copy .env.example .env   # 填写 DASHSCOPE_API_KEY / AMAP_API_KEY

# 4. 运行（常用模式）
python main.py                        # 双目深度检测（默认）
python main.py --mode detection       # 基础物体检测（单目）
python main.py --mode full_nav        # 完整导航：双目+融合+超声波+IMU
python main.py --mode nav_master      # 状态机导航（盲道/过街）
python main.py --mode voice_plan      # 语音指令 → 路线规划 → TTS
python main.py --mode navigation      # Web 导航服务（Flask + 高德）
python main.py --mode websocket       # WebSocket 服务（端口 8000）
```

---

## 3. 核心源码模块（`src/`）

### 3.1 `src/config/`
| 文件 | 说明 |
| --- | --- |
| [`detector_config.py`](src/config/detector_config.py) | 全局配置：`MODEL_PATH`（主检测模型）、`STEREO_CONFIG`（双目）、`INFERENCE_CONFIG`（单目）、TTS/颜色配置 |

### 3.2 `src/detector/` — 检测器
| 文件 | 说明 |
| --- | --- |
| [`stereo_detector.py`](src/detector/stereo_detector.py) | **双目主检测器**：双路 YOLO + 深度图 + 3D 距离估算 + 水坑识别 + 语音播报 |
| [`stereo_camera.py`](src/detector/stereo_camera.py) | USB 双目相机：采集 / 立体校正 / 深度图生成 / 区域距离查询 |
| [`yolo_detector.py`](src/detector/yolo_detector.py) | 单目 YOLO 检测 + 实体去重 + 定时语音播报 |

### 3.3 `src/detection/` — 感知与融合
| 文件 | 说明 |
| --- | --- |
| [`trafficlight_detection.py`](src/detection/trafficlight_detection.py) | 红绿灯检测（独立工作流 + 单帧模式），供过街导航使用 |
| [`multimodal_fusion.py`](src/detection/multimodal_fusion.py) | 毫米波雷达 + 视觉多模态融合决策 |
| [`ultrasonic_detector.py`](src/detection/ultrasonic_detector.py) | 超声波避障检测 |
| [`mmwave_radar.py`](src/detection/mmwave_radar.py) | 毫米波雷达驱动 |
| [`obstacle_detector_client.py`](src/detection/obstacle_detector_client.py) | YOLOE 开放词汇障碍物检测（白名单提示词 + GPU 限流） |
| [`yoloe_backend.py`](src/detection/yoloe_backend.py) | YOLOE 文本提示分割后端（找物流程核心） |
| [`yolomedia.py` / `yolomedia_yolo.py`](src/detection/yolomedia.py) | 找物/取物流程：分割 + 光流追踪 + 手部姿态 + 居中引导 |

### 3.4 `src/navigation/` — 导航
| 文件 | 说明 |
| --- | --- |
| [`workflow_blindpath.py`](src/navigation/workflow_blindpath.py) | 盲道导航工作流（中心线拟合/障碍避让） |
| [`workflow_crossstreet.py`](src/navigation/workflow_crossstreet.py) | 过街导航工作流（红绿灯 + 障碍物 + 斑马线） |
| [`navigation_master.py`](src/navigation/navigation_master.py) | 状态机导航控制器（IDLE→BLINDPATH→CROSSING） |
| [`imu_flow_fusion.py`](src/navigation/imu_flow_fusion.py) | IMU-光流运动补偿融合 |
| [`crosswalk_awareness.py`](src/navigation/crosswalk_awareness.py) | 斑马线/路口感知 |
| [`map_api.py`](src/navigation/map_api.py) | 高德地图 API 封装 |
| [`route_planner.py`](src/navigation/route_planner.py) | 路线规划 |
| [`voice_navigator.py`](src/navigation/voice_navigator.py) | 语音导航器（ASR→规划→TTS） |
| [`web_navigation.py`](src/navigation/web_navigation.py) | Web 导航服务 |

### 3.5 `src/audio/` — 语音
| 文件 | 说明 |
| --- | --- |
| [`audio_player.py`](src/audio/audio_player.py) | 音频/提示音播放（线程安全） |
| [`asr_core.py`](src/audio/asr_core.py) | 阿里 DashScope ASR 语音识别 |
| [`audio_stream.py`](src/audio/audio_stream.py) | 麦克风音频流采集 |
| [`audio_compressor.py`](src/audio/audio_compressor.py) | 音频压缩 |

### 3.6 `src/utils/` — 工具
| 文件 | 说明 |
| --- | --- |
| [`fusion_logger.py`](src/utils/fusion_logger.py) | 四级融合决策日志/仲裁（D1-D4 传感器） |
| [`tts_engine.py`](src/utils/tts_engine.py) | pyttsx3 中文语音播报 |
| [`color_detector.py`](src/utils/color_detector.py) | 目标颜色识别 |
| [`entity_tracker.py`](src/utils/entity_tracker.py) | 实体去重与中文播报文案 |
| [`bridge_io.py`](src/utils/bridge_io.py) | ESP32/前端桥接（JPEG 推流） |
| [`omni_client.py`](src/utils/omni_client.py) | 云/API 客户端 |
| [`qwen_extractor.py`](src/utils/qwen_extractor.py) | 千问信息提取（导航目的地解析） |
| [`imu_processor.py`](src/utils/imu_processor.py) / [`sync_recorder.py`](src/utils/sync_recorder.py) | IMU 处理 / 同步录制 |

### 3.7 `src/websocket/`
| 文件 | 说明 |
| --- | --- |
| [`imu_parser.py`](src/websocket/imu_parser.py) | WebSocket IMU 数据解析 |

---

## 4. 模型说明

### 4.1 主检测模型（本项目统一使用）
```
rod_yolo26s_aug/weights/best.pt
```
- 架构：YOLO26s（ultralytics），**detect 任务**
- 训练：ROD 路况数据集，200 epochs，imgsz 640，已含训练曲线/混淆矩阵等产物
- 说明：本项目的**双目 YOLO 主模型**。`src/config/detector_config.py` 的 `MODEL_PATH` 及 `src/detection/trafficlight_detection.py` 均指向该模型；`iterations/` 下所有推理脚本也已统一替换。

### 4.2 其他模型（`model/`）
| 文件 | 用途 |
| --- | --- |
| `yolo11s.pt` / `yolov8n.pt` | 通用检测（旧版/备用） |
| `yolo11s-seg.pt` / `yolov8n-seg.pt` | 实例分割（找物流程/YOLOE 兜底） |
| `yolo11s-pose.pt` / `yolov8n-pose.pt` | 姿态估计（手部关键点） |
| `yolo11s-cls.pt` / `yolov8n-cls.pt` / `-obb.pt` | 分类 / 旋转框任务 |
| `assets/model/hand_landmarker.task` | 手部关键点（MediaPipe） |

> 注意：`best.pt` 是 detect 任务模型，**不包含**分割掩码与姿态关键点输出，因此分割/姿态/YOLOE 后端仍使用 `model/` 下对应任务模型，请勿混用。

---

## 5. 数据集（`data/` `data2/`）

| 目录 | 说明 |
| --- | --- |
| `data/data.yaml` | 训练配置：6 类（person/car/bicycle/blind_road/stair/trash_can），带类别采样权重 |
| `data/images/train`（2618）`data/images/val`（1369） | 检测图片 |
| `data/labels/train` `data/labels/val` | YOLO 格式标注 |
| `data/voc_temp/` | VOC2006 解压数据（PNGImages/Annotations/ImageSets） |
| `data2/data.yaml` | 9 类测试配置（Curb/盲道/红绿灯/斑马线等），`data2/images/val` 小样本测试集 |

> 原始 VOC2006 压缩包（`.tar.zip` / `.tar`）与项目无依赖，已在整理时删除，可释放约 4.8GB 空间。

---

## 6. 测试（`tests/`）

| 文件 | 说明 |
| --- | --- |
| [`tests/test_fusion.py`](tests/test_fusion.py) | 多模态融合决策测试套件（A-N 共 14 个场景：冲突检测/加速告警/迟滞平滑等），当前 **14/14 全部通过** |

```bash
venv\Scripts\python.exe tests\test_fusion.py
```

---

## 7. 历史迭代脚本（`iterations/`）

按编号演进记录开发过程，均可直接运行（模型路径已统一指向 `rod_yolo26s_aug/weights/best.pt`）：

| 类别 | 脚本 |
| --- | --- |
| 基础检测 | `2.YOLO V8纯脚本测试.py`、`3.图片测试运行.py`、`4.实时检测运行.py`、`5.语音播报.py`、`7.脚本合成...py`、`9.CUDA版...py`、`10.流畅版.py`、`20.无语音播报...py` |
| 双目深度 | `17.双目测试版.py`、`17.双目深度生成与测试.py`、`17.深度图.py` |
| 传感器融合 | `1.毫米波版.py`、`11.新增超声波决策（模拟信号）.py`、`13.超声波平面建模.py`、`14.中心点.py`、`15.单次播报.py`、`16.光流法运算（1）.py` |
| 颜色/水坑 | `12.新增颜色识别功能（树莓派）.py`、`15.反光识别（水坑）.py` |
| 手部识别 | `18.手部识别.py` |
| 硬件检测 | `6.CUDA支持检测.py`、`6.GPU可用验证（训练用）.py`、`6.PyTorch（CUDA检测）.py`、`6.运行前硬件检测.py` |
| 模型训练 | `模型训练组1（base）.py` ~ `4.py`、`消融实验.py`、`雷达+相机训练.py`、`1.超声波模型训练.py` |

---

## 8. 前端与资源（`static/` `templates/` `assets/`）

| 位置 | 说明 |
| --- | --- |
| `static/vision.css`、`vision.js`、`vision_renderer.js`、`visualizer.js`、`main.js` | 实时可视化前端（检测/深度/找物引导） |
| `static/models/aiglass.glb` | 眼镜 3D 模型 |
| `templates/index.html` | Web 页面入口 |
| `assets/music/` `assets/voice/` | 导航方向提示音 / 语音提示（红灯、斑马线、盲道等） |
| `assets/model/hand_landmarker.task` | 手部关键点模型 |

---

## 9. 文档

| 文件 | 说明 |
| --- | --- |
| [`README.md`](README.md) | 项目总览与配置说明 |
| [`EVALUATION.md`](EVALUATION.md) | 项目评估记录 |
| [`docs/附件2_结题报告书_项目内容简介及项目成果.md`](docs/附件2_结题报告书_项目内容简介及项目成果.md) | 结题报告 |

---

## 10. 本次整理变更记录（2026-08-27）

1. **统一检测模型**：所有通用 YOLO 检测调用切换至 `rod_yolo26s_aug/weights/best.pt`（`src/config/detector_config.py`、`src/detection/trafficlight_detection.py`、`iterations/` 全部推理脚本、`README.md`）。
2. **修正失效路径**：`data/data.yaml`、`data2/data.yaml` 中旧工程路径 `E:/导盲设备python/...` 修正为 `E:/AIglasses/...`。
3. **去重整理**：
   - 删除 `iterations/传感器融合/`、`iterations/双目深度/` 中 10 个与根目录逐字节相同的重复脚本；
   - 删除空文件 `iterations/12.颜色识别（模拟）.py` 与空目录 `YOLO检测/`、`导航辅助/`、`模型训练/`；
   - 删除根目录散落文件 `yolo11n.pt`、`yolov8n.pt`、`model.txt`；
   - 删除冗余 VOC 数据压缩包（`.tar.zip` 与解压 `.tar`，约 4.8GB）；
   - 删除模型残片 `model/yolov8x-pose.pt.*.partial` 与重复的 `models/yolo11s.pt`、空 `models/` 目录；
   - 删除精简虚拟环境 `.venv/`（保留完整 `venv/`）。
4. **规范化**：`test_fusion.py` 移入 `tests/`，修正导入路径与日志目录（14/14 测试通过）。
