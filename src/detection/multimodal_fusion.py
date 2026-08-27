import cv2
import numpy as np
from typing import Optional, Tuple, List, Dict
from dataclasses import dataclass

@dataclass
class FusionResult:
    has_obstacle: bool
    distance: float
    angle: float
    confidence: float
    source: str
    visual_bbox: Optional[Tuple[int, int, int, int]] = None
    risk_level: str = "safe"

class MultimodalFusion:
    def __init__(self):
        self.radar = None
        self.radar_enabled = False
        self.radar_weight = 0.6
        self.vision_weight = 0.4
        self.distance_history = []
        self.max_history = 5
        self.safe_threshold = 5.0
        self.warning_threshold = 3.0
        self.danger_threshold = 1.5
    
    def enable_radar(self, port: str = "COM3") -> bool:
        try:
            from .mmwave_radar import get_radar
            self.radar = get_radar(port)
            if self.radar.connect() and self.radar.start():
                self.radar_enabled = True
                return True
        except Exception:
            pass
        return False
    
    def disable_radar(self):
        if self.radar:
            self.radar.disconnect()
            self.radar_enabled = False
    
    def _filter_distance(self, distance: float) -> float:
        self.distance_history.append(distance)
        if len(self.distance_history) > self.max_history:
            self.distance_history.pop(0)
        return sum(self.distance_history) / len(self.distance_history)
    
    def _get_radar_obstacle(self) -> Optional[Tuple[float, float, int]]:
        if not self.radar_enabled or not self.radar:
            return None
        warning = self.radar.get_obstacle_warning(threshold=10.0)
        if warning:
            distance, angle = warning
            return (distance, angle, 255)
        return None
    
    def _get_vision_obstacle(self, frame: np.ndarray) -> Optional[Tuple[float, float, int, Tuple[int, int, int, int]]]:
        try:
            H, W = frame.shape[:2]
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                largest_contour = max(contours, key=cv2.contourArea)
                x, y, w, h = cv2.boundingRect(largest_contour)
                reference_height_at_1m = H * 0.5
                estimated_distance = reference_height_at_1m / (h + 1e-6)
                center_x = x + w // 2
                angle = ((center_x - W // 2) / (W // 2)) * 60
                area_ratio = cv2.contourArea(largest_contour) / (H * W)
                confidence = min(255, int(area_ratio * 1000))
                return (estimated_distance, angle, confidence, (x, y, w, h))
        except Exception:
            pass
        return None
    
    def _calculate_risk_level(self, distance: float) -> str:
        if distance < self.danger_threshold:
            return "danger"
        elif distance < self.warning_threshold:
            return "warning"
        elif distance < self.safe_threshold:
            return "caution"
        else:
            return "safe"
    
    def fuse(self, frame: np.ndarray) -> FusionResult:
        radar_data = self._get_radar_obstacle()
        vision_data = self._get_vision_obstacle(frame)
        
        if radar_data and not vision_data:
            distance, angle, confidence = radar_data
            filtered_distance = self._filter_distance(distance)
            return FusionResult(
                has_obstacle=True,
                distance=filtered_distance,
                angle=angle,
                confidence=confidence / 255.0,
                source="radar",
                risk_level=self._calculate_risk_level(filtered_distance)
            )
        
        if vision_data and not radar_data:
            distance, angle, confidence, bbox = vision_data
            filtered_distance = self._filter_distance(distance)
            return FusionResult(
                has_obstacle=True,
                distance=filtered_distance,
                angle=angle,
                confidence=confidence / 255.0,
                source="vision",
                visual_bbox=bbox,
                risk_level=self._calculate_risk_level(filtered_distance)
            )
        
        if radar_data and vision_data:
            r_distance, r_angle, r_conf = radar_data
            v_distance, v_angle, v_conf, v_bbox = vision_data
            
            fused_distance = (r_distance * self.radar_weight * r_conf + 
                             v_distance * self.vision_weight * v_conf) / \
                            (self.radar_weight * r_conf + self.vision_weight * v_conf)
            fused_angle = (r_angle * self.radar_weight + 
                          v_angle * self.vision_weight)
            fused_conf = min(255, int((r_conf + v_conf) / 2))
            filtered_distance = self._filter_distance(fused_distance)
            
            return FusionResult(
                has_obstacle=True,
                distance=filtered_distance,
                angle=fused_angle,
                confidence=fused_conf / 255.0,
                source="fusion",
                visual_bbox=v_bbox,
                risk_level=self._calculate_risk_level(filtered_distance)
            )
        
        return FusionResult(
            has_obstacle=False,
            distance=0.0,
            angle=0.0,
            confidence=0.0,
            source="none"
        )
    
    def draw_overlay(self, frame: np.ndarray, result: FusionResult) -> np.ndarray:
        overlay = frame.copy()
        H, W = overlay.shape[:2]
        
        if result.has_obstacle:
            text = f"障碍物: {result.distance:.1f}m, {result.angle:.1f}°"
            color = (0, 0, 255) if result.risk_level == "danger" else \
                    (0, 255, 255) if result.risk_level == "warning" else (0, 255, 0)
            
            cv2.putText(overlay, text, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
            
            risk_text = {"safe": "安全", "caution": "注意", 
                        "warning": "警告", "danger": "危险"}[result.risk_level]
            cv2.putText(overlay, risk_text, (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
            
            cv2.putText(overlay, f"来源: {result.source}", (10, 90), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            if result.visual_bbox:
                x, y, w, h = result.visual_bbox
                cv2.rectangle(overlay, (x, y), (x + w, y + h), color, 2)
        
        return overlay

_fusion_instance = None

def get_fusion() -> MultimodalFusion:
    global _fusion_instance
    if _fusion_instance is None:
        _fusion_instance = MultimodalFusion()
    return _fusion_instance