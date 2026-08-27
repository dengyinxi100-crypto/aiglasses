"""
双目视觉检测器（目标产物主检测器）
集成 USB双目相机 + 立体校正 + YOLO双路检测 + 深度图 + 3D距离估算
参考：iterations/17.双目深度生成与测试.py、iterations/17.深度图.py
"""
import cv2
import numpy as np
import time
import threading
from ultralytics import YOLO

from ..utils.color_detector import ColorDetector
from ..utils.entity_tracker import CLASS_CONFIG


def _adjust_brightness(frame: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if np.mean(gray) < 50:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        v_adj = np.clip(v + 80, 0, 255).astype(np.uint8)
        return cv2.cvtColor(cv2.merge((h, s, v_adj)), cv2.COLOR_HSV2BGR)
    return frame


def _detect_puddles(frame: np.ndarray, yolo_results) -> tuple:
    frame_h, frame_w = frame.shape[:2]
    puddle_count, puddle_boxes = 0, []

    ground_y = int(frame_h * 0.7)
    ground_roi = frame[ground_y:, :]
    if ground_roi.size == 0:
        return frame, puddle_count, []

    hsv_ground = cv2.cvtColor(ground_roi, cv2.COLOR_BGR2HSV)
    _, bright_mask = cv2.threshold(hsv_ground[:, :, 2], 200, 255, cv2.THRESH_BINARY)
    bright_mask = cv2.GaussianBlur(bright_mask, (5, 5), 0)
    blue_mask = cv2.inRange(hsv_ground, np.array([90, 50, 0]), np.array([130, 255, 255]))
    puddle_mask = cv2.bitwise_and(bright_mask, blue_mask)

    glass_classes = {"window", "mirror", "glass", "door"}
    glass_boxes = []
    for box in yolo_results.boxes:
        cls_name = yolo_results.names[int(box.cls)]
        if cls_name in glass_classes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            glass_boxes.append((x1, y1, x2, y2))

    contours, _ = cv2.findContours(puddle_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 800:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        rect_area = w * h
        rectangularity = area / rect_area if rect_area > 0 else 0
        if rectangularity > 0.85:
            continue
        cx, cy = x + w // 2, ground_y + y + h // 2
        if any(gx1 < cx < gx2 and gy1 < cy < gy2 for gx1, gy1, gx2, gy2 in glass_boxes):
            continue

        puddle_count += 1
        gx1, gy1 = x, ground_y + y
        gx2, gy2 = x + w, ground_y + y + h
        puddle_boxes.append((gx1, gy1, gx2, gy2))
        cv2.rectangle(frame, (gx1, gy1), (gx2, gy2), (255, 255, 0), 3)
        text = "水坑"
        ts = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
        tx, ty = gx1 + 10, gy1 - 10 if gy1 - 10 > 0 else gy1 + 30
        cv2.rectangle(frame, (tx - 5, ty - ts[1] - 5),
                      (tx + ts[0] + 5, ty + 5), (255, 255, 0), -1)
        cv2.putText(frame, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    return frame, puddle_count, puddle_boxes


class StereoDetector:
    """双目视觉检测器 - 目标产物默认检测器"""

    def __init__(self, model_path: str, cam_id: int = 0,
                 resolution: tuple = (1280, 480),
                 conf: float = 0.3, imgsz: int = 480,
                 speak_interval: float = 1.5,
                 use_rectify: bool = True):
        from .stereo_camera import USBStereoCamera

        self.stereo_cam = USBStereoCamera(
            cam_id=cam_id, resolution=resolution, use_rectify=use_rectify
        )
        self.model = YOLO(model_path)
        print(f"[STEREO] YOLO模型加载成功：{model_path}")

        self.conf = conf
        self.imgsz = imgsz
        self.speak_interval = speak_interval
        self.color_detector = ColorDetector()
        self.tts_callback = None
        self.last_speak_time = 0.0
        self.running = False
        self.speak_lock = threading.Lock()

    def set_tts_callback(self, callback):
        self.tts_callback = callback

    def _speak(self, text: str):
        if self.tts_callback:
            try:
                self.tts_callback(text)
            except Exception as e:
                print(f"[STEREO] TTS播报失败: {e}")

    def _process_dual_detection(self, left_frame: np.ndarray,
                                right_frame: np.ndarray,
                                depth_3d: np.ndarray = None) -> dict:
        left_bright = _adjust_brightness(left_frame)
        right_bright = _adjust_brightness(right_frame)

        device = 0 if cv2.cuda.getCudaEnabledDeviceCount() > 0 else "cpu"
        yolo_left = self.model.predict(
            source=left_bright, conf=self.conf, imgsz=self.imgsz,
            device=device, verbose=False
        )[0]
        yolo_right = self.model.predict(
            source=right_bright, conf=self.conf, imgsz=self.imgsz,
            device=device, verbose=False
        )[0]

        left_drawn = yolo_left.plot(conf=False, labels=True, line_width=2)
        right_drawn = yolo_right.plot(conf=False, labels=True, line_width=2)

        left_final, pl = _detect_puddles(left_drawn, yolo_left)
        right_final, pr = _detect_puddles(right_drawn, yolo_right)
        total_puddle = pl + pr

        def _collect_obstacles(yolo_result, frame_bright, depth_3d_arr):
            obstacles = []
            for box in yolo_result.boxes:
                cls_name = yolo_result.names[int(box.cls)]
                if cls_name not in CLASS_CONFIG:
                    continue
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                hh, ww = frame_bright.shape[:2]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(ww, x2), min(hh, y2)
                roi = frame_bright[y1:y2, x1:x2]
                color = self.color_detector.get_dominant_color(roi) \
                    if cls_name != "person" else "未知颜色"

                distance = -1.0
                if depth_3d_arr is not None:
                    distance = self.stereo_cam.get_min_distance_in_region(
                        depth_3d_arr, x1, y1, x2, y2
                    )

                obstacles.append((cls_name, color, distance, (x1, y1, x2, y2)))
            return obstacles

        left_obstacles = _collect_obstacles(yolo_left, left_bright, depth_3d)
        right_obstacles = _collect_obstacles(yolo_right, right_bright, depth_3d)

        current_obstacles = list(left_obstacles)
        for cls, color, dist, bbox in right_obstacles:
            if not any(cls == o[0] for o in current_obstacles):
                current_obstacles.append((cls, color, dist, bbox))

        return {
            "left_frame": left_final,
            "right_frame": right_final,
            "obstacles": current_obstacles,
            "puddle_count": total_puddle,
        }

    def _generate_report(self, obstacles: list, puddle_count: int) -> str:
        if not obstacles and puddle_count == 0:
            return ""

        stats = {}
        nearest = {}
        for cls, color, dist, _ in obstacles:
            key = (cls, color)
            stats[key] = stats.get(key, 0) + 1
            if dist > 0 and (key not in nearest or dist < nearest[key]):
                nearest[key] = dist

        parts = []
        for (cls, color), count in stats.items():
            chinese_cls, unit = CLASS_CONFIG[cls]
            if cls == "person":
                if (cls, color) in nearest:
                    parts.append(f"{chinese_cls}{count}{unit}，最近{nearest[(cls, color)]:.1f}米")
                else:
                    parts.append(f"{chinese_cls}{count}{unit}")
            else:
                if (cls, color) in nearest:
                    parts.append(f"{color}{chinese_cls}{count}{unit}，最近{nearest[(cls, color)]:.1f}米")
                else:
                    parts.append(f"{color}{chinese_cls}{count}{unit}")

        if puddle_count > 0:
            parts.append(f"{puddle_count}个水坑")

        return f"前方检测到：{', '.join(parts)}，请注意避让"

    def process_frame(self) -> dict:
        """
        处理一帧数据

        Returns:
            dict: left/right检测画面, depth_map(彩色), depth_3d, combined_view, report_text
        """
        result_tuple = self.stereo_cam.read()
        if result_tuple[0] is None:
            return {}

        left_raw, right_raw, left_rect, right_rect, depth_col, depth_3d = result_tuple

        det = self._process_dual_detection(left_rect, right_rect, depth_3d)

        obstacles = det["obstacles"]
        puddle_count = det["puddle_count"]
        report = self._generate_report(obstacles, puddle_count)

        lf, rf = det["left_frame"], det["right_frame"]
        if lf.shape[0] != rf.shape[0]:
            rf = cv2.resize(rf, (rf.shape[1], lf.shape[0]))

        cv2.putText(lf, "Left (Rectified + Detection)", (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(rf, "Right (Rectified + Detection)", (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        combined = np.hstack((lf, rf))

        cv2.putText(depth_col, "Depth Map", (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        return {
            "combined_view": combined,
            "depth_map": depth_col,
            "depth_3d": depth_3d,
            "report_text": report,
            "obstacles": obstacles,
            "puddle_count": puddle_count,
        }

    def run(self, show: bool = True):
        self.running = True
        print("[STEREO] 双目视觉检测开始（按 Q 退出）")

        try:
            while self.running:
                result = self.process_frame()
                if not result:
                    time.sleep(0.1)
                    continue

                now = time.time()
                report = result.get("report_text", "")
                if report and (now - self.last_speak_time) > self.speak_interval:
                    self._speak(report)
                    self.last_speak_time = now

                if show:
                    cv2.imshow("1. Left + Right Detection",
                               result.get("combined_view"))
                    cv2.imshow("2. Depth Map",
                               result.get("depth_map"))

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("[STEREO] 用户触发退出")
                    break

        except KeyboardInterrupt:
            print("[STEREO] 用户中断")
        finally:
            self.stop()

    def stop(self):
        self.running = False
        if hasattr(self, 'stereo_cam'):
            self.stereo_cam.release()
        cv2.destroyAllWindows()
        print("[STEREO] 检测已停止")
