from ..detector.yolo_detector import YoloDetector
from .trafficlight_detection import (
    init_model as init_traffic_light_model,
    process_single_frame as process_traffic_light_frame,
    reset_detection_state as reset_traffic_light_state,
)
from .obstacle_detector_client import ObstacleDetectorClient
from .mmwave_radar import MMWaveRadar, get_radar, RadarFrame, RadarPoint
from .multimodal_fusion import MultimodalFusion, get_fusion, FusionResult

try:
    from .yolomedia_yolo import main as yolomedia_main
    YOLOMEDIA_AVAILABLE = True
    YOLOMEDIA_BACKEND = "YOLOv8 Pose"
except ImportError as e:
    try:
        from .yolomedia import main as yolomedia_main
        YOLOMEDIA_AVAILABLE = True
        YOLOMEDIA_BACKEND = "MediaPipe"
    except ImportError:
        yolomedia_main = None
        YOLOMEDIA_AVAILABLE = False
        YOLOMEDIA_BACKEND = "Unavailable"

from .ultrasonic_detector import UltrasonicDetector, get_ultrasonic_detector, UltrasonicSensor

try:
    from .yoloe_backend import YoloEBackend
except ImportError:
    YoloEBackend = None

__all__ = [
    'YoloDetector',
    'init_traffic_light_model',
    'process_traffic_light_frame',
    'reset_traffic_light_state',
    'ObstacleDetectorClient',
    'yolomedia_main',
    'YoloEBackend',
    'YOLOMEDIA_AVAILABLE',
    'YOLOMEDIA_BACKEND',
    'MMWaveRadar',
    'get_radar',
    'RadarFrame',
    'RadarPoint',
    'MultimodalFusion',
    'get_fusion',
    'FusionResult',
    'UltrasonicDetector',
    'get_ultrasonic_detector',
    'UltrasonicSensor',
]