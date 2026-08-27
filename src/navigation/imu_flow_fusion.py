import numpy as np
import cv2
from dataclasses import dataclass
from typing import Optional, Tuple
from ..utils.imu_processor import Orientation, get_imu_processor

@dataclass
class FusionResult:
    stabilized_mask: Optional[np.ndarray]
    confidence: float
    motion_compensated: bool
    imu_contribution: float
    flow_contribution: float

class IMUFlowFusion:
    def __init__(self):
        self.imu_processor = get_imu_processor()
        self.prev_orientation: Optional[Orientation] = None
        self.prev_gray: Optional[np.ndarray] = None
        self.imu_weight = 0.3
        self.flow_weight = 0.7
        self.motion_threshold = 2.0
        self.lk_params = dict(
            winSize=(15, 15),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
        )
    
    def _estimate_motion_from_imu(self, curr_orientation: Orientation) -> Optional[Tuple[float, float, float]]:
        if self.prev_orientation is None:
            self.prev_orientation = curr_orientation
            return None
        d_roll = curr_orientation.roll - self.prev_orientation.roll
        d_pitch = curr_orientation.pitch - self.prev_orientation.pitch
        d_yaw = curr_orientation.yaw - self.prev_orientation.yaw
        self.prev_orientation = curr_orientation
        if abs(d_roll) < self.motion_threshold and \
           abs(d_pitch) < self.motion_threshold and \
           abs(d_yaw) < self.motion_threshold:
            return None
        return (d_pitch, d_roll, d_yaw)
    
    def _apply_motion_compensation(self, mask: np.ndarray, motion: Tuple[float, float, float], 
                                   image_shape: Tuple[int, int]) -> np.ndarray:
        d_pitch, d_roll, d_yaw = motion
        H, W = image_shape[:2]
        pixels_per_degree = (W / 2) / 30.0
        dx = int(d_roll * pixels_per_degree)
        dy = int(d_pitch * pixels_per_degree)
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        compensated_mask = cv2.warpAffine(mask, M, (W, H), 
                                         borderMode=cv2.BORDER_CONSTANT, 
                                         borderValue=0)
        return compensated_mask
    
    def _stabilize_with_flow(self, curr_gray: np.ndarray, mask: np.ndarray) -> Optional[np.ndarray]:
        if self.prev_gray is None:
            self.prev_gray = curr_gray.copy()
            return mask
        mask_points = cv2.goodFeaturesToTrack(
            curr_gray, 
            mask=mask, 
            maxCorners=100,
            qualityLevel=0.01,
            minDistance=10
        )
        if mask_points is None or len(mask_points) < 5:
            self.prev_gray = curr_gray.copy()
            return mask
        next_points, status, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_gray, curr_gray,
            mask_points, None,
            **self.lk_params
        )
        good_prev = mask_points[status == 1]
        good_next = next_points[status == 1]
        if len(good_prev) < 5:
            self.prev_gray = curr_gray.copy()
            return mask
        M, _ = cv2.estimateAffinePartial2D(good_prev, good_next)
        if M is None:
            self.prev_gray = curr_gray.copy()
            return mask
        H, W = mask.shape[:2]
        stabilized_mask = cv2.warpAffine(mask, M, (W, H),
                                        borderMode=cv2.BORDER_CONSTANT,
                                        borderValue=0)
        self.prev_gray = curr_gray.copy()
        return stabilized_mask
    
    def fuse(self, curr_gray: np.ndarray, raw_mask: np.ndarray) -> FusionResult:
        if raw_mask is None or raw_mask.size == 0:
            return FusionResult(
                stabilized_mask=None,
                confidence=0.0,
                motion_compensated=False,
                imu_contribution=0.0,
                flow_contribution=0.0
            )
        curr_orientation = self.imu_processor.get_orientation()
        flow_stabilized = self._stabilize_with_flow(curr_gray, raw_mask)
        motion = self._estimate_motion_from_imu(curr_orientation)
        
        if motion is not None:
            compensated_mask = self._apply_motion_compensation(
                flow_stabilized, motion, curr_gray.shape
            )
            fused_mask = cv2.addWeighted(
                flow_stabilized, self.flow_weight,
                compensated_mask, self.imu_weight,
                0
            )
            return FusionResult(
                stabilized_mask=(fused_mask >= 128).astype(np.uint8) * 255,
                confidence=0.85,
                motion_compensated=True,
                imu_contribution=self.imu_weight,
                flow_contribution=self.flow_weight
            )
        else:
            return FusionResult(
                stabilized_mask=flow_stabilized,
                confidence=0.9,
                motion_compensated=False,
                imu_contribution=0.0,
                flow_contribution=1.0
            )
    
    def reset(self):
        self.prev_orientation = None
        self.prev_gray = None

_fusion_instance = None

def get_imu_flow_fusion() -> IMUFlowFusion:
    global _fusion_instance
    if _fusion_instance is None:
        _fusion_instance = IMUFlowFusion()
    return _fusion_instance