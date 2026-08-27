"""
AI Glasses 配置模块
目标产物：双目相机导盲设备

STEREO_CONFIG 为主配置（默认模式）
INFERENCE_CONFIG 为单目检测配置（兼容模式）
"""
import os

# 统一使用 ROD 数据集训练的双目 YOLO 检测模型
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODEL_PATH = os.path.join(_PROJECT_ROOT, "rod_yolo26s_aug", "weights", "best.pt")

INFERENCE_CONFIG = {
    "source": 0,
    "show": False,
    "confidence": 0.5,
    "image_size": 640,
    "device": 0,
    "broadcast_interval": 5,
    "frame_skip": 1
}

STEREO_CONFIG = {
    "cam_id": 0,
    "resolution": (1280, 480),
    "confidence": 0.3,
    "image_size": 480,
    "speak_interval": 1.5,
    "show": True,
    "use_rectify": True,
    "model_path": MODEL_PATH,
}

COLOR_CONFIG = {
    "IOU_THRESHOLD": 0.4,
    "MIN_COLOR_PERCENTAGE": 0.2
}

TTS_CONFIG = {
    "rate": 150,
    "volume": 1.0,
    "language": "zh"
}
