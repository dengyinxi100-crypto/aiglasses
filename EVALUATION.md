# AI Glasses (AIGlasses) - 项目评价报告

**版本:** 2.1
**评价日期:** 2026-05-18
**项目范围:** 全栈导盲眼镜系统，集成双目立体视觉、多模态融合、毫米波雷达、超声波、IMU 和语音导航。

---

## 1. 项目概览

### 1.1 代码规模

| 指标 | 数值 |
| --- | --- |
| 源文件总数 (src) | 44 |
| 源码行数 (src) | 12,908 |
| 根目录 .py 文件 | 4 (main.py, test_fusion.py, app_main.py, setup.py) |
| 根目录代码行数 | 1,142 |
| 项目总行数 | ~14,050 |
| 子包数量 | 7 (audio, config, detection, detector, navigation, utils, websocket) |
| 静态资源 (JS/CSS/HTML/GLB) | 7 个文件 |
| 预训练模型 (权重文件) | ~10 个文件 |
| 历史迭代脚本 | 30+ 实验脚本 |

### 1.2 目标硬件

| 组件 | 规格 |
| --- | --- |
| 相机 | 单 USB 双目相机, 1280x480, 基线 ~120mm |
| 雷达 | 毫米波雷达, COM 接口 (pyserial) |
| 超声波 | HC-SR04 (GPIO) 或模拟模式 |
| IMU | 头部 IMU (通过 WebSocket/COM) |
| 音频 | 麦克风 + 扬声器, pyttsx3 TTS |

---

## 2. 架构分析

### 2.1 包依赖图

```
main.py
   |
   +-- src/detector/          (yolo_detector, stereo_camera, stereo_detector)
   |     +-- src/config/      (detector_config)
   |     +-- src/detection/   (跨包导入: YoloDetector)
   |
   +-- src/detection/         (mmwave_radar, multimodal_fusion, ultrasonic, YOLOE, traffic_light)
   |     +-- src/detector/    (通过 __init__ 跨包引用)
   |
   +-- src/navigation/        (NavigationMaster, VoiceNavigator, RoutePlanner, IMUFlowFusion)
   |     +-- src/utils/       (tts, omni_client, qwen_extractor)
   |
   +-- src/utils/             (fusion_logger, bridge_io, imu_processor, sync_recorder, ...)
   |
   +-- src/audio/             (audio_player, asr_core, audio_stream)
   |
   +-- src/websocket/         (imu_parser)
```

### 2.2 架构风格

- **分层模块化**，面向服务的子包
- **单例工厂模式** 管理共享资源 (get_fusion(), get_radar(), get_imu_flow_fusion() 等)
- **配置集中化** 在 src/config/detector_config.py
- **条件导入回退** 实现跨平台兼容 (YOLOv8 Pose vs MediaPipe, YOLOE vs YOLO)

### 2.3 优势

- 按传感器模态清晰划分 (detector vs detection 是合理拆分)
- 5+ 个模块一致使用单例工厂命名规范 (get_xxx())
- 所有入口点集中管理在 main.py 中，使用 argparse
- 密钥和设备配置使用环境变量管理

### 2.4 架构问题

| 问题 | 严重度 | 详情 |
| --- | --- | --- |
| 跨包再导出 | 中 | detection/__init__ 从 detector/ 再导出 YoloDetector，两个路径指向同一个类 |
| 顶层 init 为空 | 中 | src/__init__.py 仅有 docstring，不导出任何内容 |
| FusionResult 命名冲突 | 中 | detection（多模态）和 navigation（IMU 光流）中各有一个 FusionResult，语义不同 |
| __all__ 与 import * 不匹配 | 低 | utils/__init__ 使用 from .utils import * 但 __all__ 未列出这些符号 |
| 名称覆盖 | 低 | utils/__init__ 两次导入 extract_english_label，第二次静默覆盖第一次 |

---

## 3. 模块完成度矩阵

### 3.1 包导出完成度

| 包 | 文件数 | 已导出 | 缺失 | 完成度 |
| --- | --- | --- | --- | --- |
| src/__init__.py | 7 个子包 | 0 | 7 个子包 | 0% |
| audio/ | 4 | 3 | AudioCompressor, CompressionCache | 75% |
| config/ | 1 | 5 个常量 | 0 | 100% |
| detection/ | 8 | 17 个符号 | 0 | 100% |
| detector/ | 3 | 3 个类 | 0 | 100% |
| navigation/ | 9 | 15 个符号 | 0 | 100% |
| utils/ | 11 | 22 个符号 | 0 | 100% |
| websocket/ | 1 | 2 个符号 | 0 | 100% |

### 3.2 模块实现深度

| 模块 | 行数 | 实现详情 |
| --- | --- | --- |
| workflow_blindpath.py | 3,262 | 完整盲道导航流水线，集成 YOLOE、GPU slots、AMP |
| workflow_crossstreet.py | 1,818 | 过街导航，交通灯感知 |
| yolomedia_yolo.py | 1,169 | YOLOv8 Pose 手部检测 + 语音交互 |
| yolomedia.py | 1,578 | 遗留 MediaPipe 手部检测（回退方案） |
| navigation_master.py | 699 | 状态机: IDLE -> BLINDPATH -> CROSSING |
| fusion_logger.py | 629 | 多传感器融合日志、DistanceTracker、冲突检测 |
| trafficlight_detection.py | 624 | 交通灯颜色/状态识别 |
| stereo_detector.py | 283 | 双目立体 + YOLO + 3D 距离估算 |
| stereo_camera.py | 256 | 相机标定、stereoRectify、SGBM、reprojectImageTo3D |
| mmwave_radar.py | 150 | 毫米波雷达串口 COM 接口 |

### 3.3 运行模式完成度

| 模式 | 处理器 | 状态 | 依赖 |
| --- | --- | --- | --- |
| stereo | run_stereo_depth() | 完整 | StereoDetector, MultimodalFusion, TTS |
| detection | run_detection() | 完整 | YoloDetector |
| full_nav | run_full_navigation() | 完整 | D1+D2+D3+D4 + fusion_logger |
| nav_master | run_nav_master() | 完整 | NavigationMaster, IMUFlowFusion |
| voice_plan | run_voice_navigation() | 完整 | VoiceNavigator, RoutePlanner |
| navigation | run_navigation_web() | 完整 | WebNavigationService (Flask) |
| websocket | run_websocket_server() | 完整 | uvicorn, app_main |

---

## 4. 接口一致性分析

### 4.1 单例工厂模式 (一致)

| 工厂函数 | 模块 | 模式 |
| --- | --- | --- |
| get_fusion_logger() | utils/fusion_logger.py | 全局单例 |
| get_fusion() | detection/multimodal_fusion.py | 全局单例 |
| get_radar() | detection/mmwave_radar.py | 全局单例 |
| get_ultrasonic_detector() | detection/ultrasonic_detector.py | 全局单例 |
| get_imu_flow_fusion() | navigation/imu_flow_fusion.py | 全局单例 |
| get_imu_parser() | websocket/imu_parser.py | 全局单例 |
| get_voice_navigator() | navigation/voice_navigator.py | 全局单例 |
| get_imu_processor() | utils/imu_processor.py | 全局单例 |

所有工厂遵循 `_instance = None` / `def get_xxx(): global _instance; if _instance is None: _instance = ...` 模式。
一致性评分: 10/10

### 4.2 命名规范一致性

| 规范 | 包 | 评分 |
| --- | --- | --- |
| PascalCase 类名 | 全部 | 10/10 |
| snake_case 函数名 | 全部 | 9/10 |
| UPPER_CASE 常量 | 仅 config/，其余混杂 | 7/10 |
| 前缀风格 (MMWave, YOLO, IMU) 不一致 | 部分模块 | 6/10 |

### 4.3 入口点一致性

main.py 中全部 7 种运行模式的函数签名一致：
- 无参数（从 STEREO_CONFIG/INFERENCE_CONFIG 全局变量读取配置）
- 分发前应用 argparse 覆盖
- try/except/finally 清理
一致性评分: 9/10

---

## 5. 代码质量指标

### 5.1 量化指标

| 指标 | 数值 |
| --- | --- |
| 总源码行数 | ~14,050 |
| 核心源文件数 | 44 |
| 平均文件大小 | ~293 行 |
| 最大文件 | workflow_blindpath.py (3,262 行) |
| 最小文件 | src/__init__.py (4 行) |
| 单例工厂数 | 8 |
| PEP8 违规 (主要) | ~15 (行长 > 120) |

### 5.2 缺陷密度 (当前)

| 类别 | 数量 | 描述 |
| --- | --- | --- |
| 致命缺陷 | 0 | 之前发现的所有致命问题均已修复 |
| 严重缺陷 | 0 | 已添加所有导入保护 |
| 警告级问题 | 2 | FusionResult 命名冲突、跨包再导出 |
| 外观问题 | 4 | __all__ 与 import*、命名规范、空 init |

### 5.3 错误处理覆盖

| 机制 | 覆盖 |
| --- | --- |
| try/except 导入保护 | 5/5 需要保护的文件 |
| 环境变量回退 | 6/6 项密钥 |
| 模型路径候选列表 | 4/4 依赖模型的文件 |
| 硬件检测回退 | 3/3 (CUDA, 超声波, OMNI) |
| 优雅的 KeyboardInterrupt | 7/7 个运行模式 |

---

## 6. 测试覆盖与结果

### 6.1 虚拟环境融合测试

| 场景 | 描述 | 状态 |
| --- | --- | --- |
| A | 全部正常，无障碍物 | PASS |
| B | 仅双目 warning | PASS |
| C | 多源一致 warning | PASS |
| D | danger vs safe 冲突 | PASS |
| E | 超声波主导（视觉失效） | PASS |
| F | IMU 运动补偿（头部转动） | PASS |
| G | 全源 DANGER 紧急制动 | PASS |
| H | 边界震荡（warning/caution 切换） | PASS |
| I | ACCEL 快速接近检测 | PASS |
| J | danger vs warning 冲突 | PASS |
| K | warning vs safe 冲突 | PASS |
| L | 三级冲突（danger+warning+safe） | PASS |
| M | 滞后防抖（3 帧保持） | PASS |
| N | ACCEL 覆盖传感器 safe 状态 | PASS |

**测试通过率: 14/14 (100%)**

### 6.2 测试覆盖维度

| 维度 | 已覆盖 |
| --- | --- |
| 正常操作 | Yes (场景 A) |
| 单传感器告警 | Yes (场景 B, E) |
| 多传感器一致 | Yes (场景 C, G) |
| 传感器冲突（全部 3 种类型） | Yes (D, J, K, L) |
| 时序加速度 | Yes (I, N) |
| 滞后防抖 | Yes (M) |
| IMU 融合 | Yes (F) |
| 边界震荡 | Yes (H) |

### 6.3 测试限制

- 无硬件在环测试（相机、雷达、超声波）
- 无跨模式集成测试
- 无性能/基准测试（负载下 FPS）
- ASR/RoutePlanner API 需要网络和密钥

---

## 7. 安全与鲁棒性

### 7.1 安全分析

| 关注点 | 状态 |
| --- | --- |
| API 密钥在环境变量中（非硬编码） | PASS（已检查 3 个位置） |
| .env 在 .gitignore 中（假定） | 假定（未验证 .gitignore） |
| 日志无密钥泄露 | PASS（fusion_logger 仅使用 ASCII） |
| 无 eval() 或危险反序列化 | PASS |
| WebSocket 输入验证 | 有限（app_main.py 基础验证） |

### 7.2 鲁棒性特性

| 特性 | 实现 |
| --- | --- |
| 模型路径回退 | 每个模型文件 4 个候选路径 |
| CUDA 自动回退 | CUDA 不可用时 GPU->CPU |
| 超声波硬件检测 | 自动检测 GPIO |
| OMNI API 惰性初始化 | 缺少 API 密钥不崩溃 |
| 音频静默回退 | 所有音频操作 try/except 保护 |
| 融合日志内存限制 | max_buffer=500 + JSONL 滚动文件 |

---

## 8. 发现的问题 (当前快照)

### 8.1 剩余问题 (非致命)

| # | 严重度 | 文件 | 问题 | 影响 |
| --- | --- | --- | --- | --- |
| 1 | 中 | src/__init__.py | 不导出任何内容；from src import X 失败 | 用户困惑 |
| 2 | 中 | detection/ + navigation/ | 两个 FusionResult 语义不同 | 导入混淆，潜在缺陷 |
| 3 | 中 | detection/__init__.py | 跨包导入 YoloDetector | 模块边界模糊 |
| 4 | 低 | utils/__init__.py | from .utils import * 不在 __all__ 中 | API 表面不一致 |
| 5 | 低 | utils/__init__.py | extract_english_label 被静默覆盖 | 维护风险 |
| 6 | 低 | audio/__init__.py | AudioCompressor 未导出 | API 表面不完整 |
| 7 | 低 | iterations/ | 11 对重复文件 | 仓库臃肿 |

### 8.2 已修复问题 (历史)

跨之前迭代已修复 13+ 个历史问题，包括：
- MODEL_PATH 目录名拼写错误 (models/ -> model/)
- bridge_io 导入缺失
- 音频文件名不匹配 (英文 -> 中文)
- API 密钥硬编码（3 处）
- 绝对导入 vs 相对导入（3 个文件）
- Unicode GBK 编码错误 (fusion_logger, test_fusion)
- YOLOE 无保护导入 (obstacle_detector_client)
- sync_recorder 裸导入 (audio_stream)
- make_fusion_decision 循环内导入 (main.py)

---

## 9. 维度评分

### 9.1 加权评估矩阵

| 维度 | 权重 | 得分 | 加权得分 | 评价 |
| --- | --- | --- | --- | --- |
| 功能完整性 | 20% | 88 | 17.6 | 7 种模式、D1-D4 融合、完整语音导航闭环 |
| 架构设计 | 15% | 78 | 11.7 | 分层模块化，存在跨包耦合和命名冲突 |
| 代码质量 | 15% | 82 | 12.3 | 工厂模式清晰，部分 __all__ 不一致 |
| 错误处理与鲁棒性 | 15% | 88 | 13.2 | 全面的回退机制，滚动日志 |
| 可测试性与验证 | 15% | 90 | 13.5 | 14/14 虚拟测试，融合日志验证 |
| 文档与可用性 | 10% | 75 | 7.5 | README 良好，缺乏行内文档 |
| 安全性 | 5% | 90 | 4.5 | API 密钥仅环境变量，无硬编码 |
| 可维护性 | 5% | 72 | 3.6 | workflow_blindpath.py 3262 行过大 |