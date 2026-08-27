"""
四重融合日志埋点模块
记录 full_nav 模式下每个传感器模块的数据融合结果和决策过程

数据源：
  D1 - 双目深度 (StereoDetector -> depth_3d)
  D2 - 多模态融合 (MultimodalFusion -> vision+radar)
  D3 - 超声波避障 (UltrasonicDetector)
  D4 - IMU光流稳定 (IMUFlowFusion)

新增能力：
  1. 时间窗口距离变化率检测（加速度预警）
  2. 三级冲突检测（danger/warning/safe 两两冲突）
  3. 日志滚动写入文件（防内存溢出）

日志级别：
  TRACE  - 每个传感器原始数据
  DEBUG  - 融合计算中间值
  INFO   - 决策结果摘要
  WARN   - 冲突/降级
"""
import json
import os
import time
import threading
import collections
from dataclasses import dataclass, field, asdict
from typing import Optional, List, Dict, Any, Deque, Tuple


DISTANCE_WINDOW_SECONDS = 2.0
APPROACH_SPEED_WARN_THRESHOLD = 1.5
APPROACH_SPEED_DANGER_THRESHOLD = 3.0
ACCELERATION_WARN_THRESHOLD = 2.0
DISTANCE_RATE_MIN_SAMPLES = 3


class DistanceTracker:
    """时间窗口内的距离变化率检测器（加速度预警）"""

    def __init__(self, window_seconds: float = DISTANCE_WINDOW_SECONDS):
        self.window_seconds = window_seconds
        self.history: Deque[Tuple[float, float]] = collections.deque()

    def feed(self, distance: float, timestamp: float = None) -> None:
        if distance <= 0:
            return
        ts = timestamp if timestamp is not None else time.time()
        self.history.append((ts, distance))
        cutoff = ts - self.window_seconds
        while self.history and self.history[0][0] < cutoff:
            self.history.popleft()

    def get_rate(self) -> dict:
        """计算距离变化率和加速度"""
        result = {
            "approach_speed_ms": 0.0,
            "approach_accel_ms2": 0.0,
            "alert": False,
            "alert_level": "safe",
            "message": "",
            "sample_count": len(self.history),
        }
        if len(self.history) < DISTANCE_RATE_MIN_SAMPLES:
            return result

        n = len(self.history)
        speeds = []
        for i in range(1, n):
            dt = self.history[i][0] - self.history[i - 1][0]
            dd = self.history[i - 1][1] - self.history[i][1]
            if dt > 0.001:
                speeds.append(dd / dt)

        if not speeds:
            return result

        result["approach_speed_ms"] = sum(speeds) / len(speeds)

        if len(speeds) >= 2:
            accels = []
            for i in range(1, len(speeds)):
                dt = self.history[i + 1][0] - self.history[i][0] if i + 1 < n else 0.1
                if dt > 0.001:
                    accels.append((speeds[i] - speeds[i - 1]) / dt)
            if accels:
                result["approach_accel_ms2"] = sum(accels) / len(accels)

        speed = result["approach_speed_ms"]
        accel = result["approach_accel_ms2"]

        if speed > APPROACH_SPEED_DANGER_THRESHOLD or accel > ACCELERATION_WARN_THRESHOLD * 2:
            result["alert"] = True
            result["alert_level"] = "danger"
            result["message"] = f"DANGER: fast approach {speed:.1f}m/s, accel {accel:.1f}m/s2"
        elif speed > APPROACH_SPEED_WARN_THRESHOLD or accel > ACCELERATION_WARN_THRESHOLD:
            result["alert"] = True
            result["alert_level"] = "warning"
            result["message"] = f"WARNING: approach {speed:.1f}m/s"
        elif speed > 0.3:
            result["alert"] = True
            result["alert_level"] = "caution"
            result["message"] = f"approaching at {speed:.1f}m/s"

        return result

    def clear(self):
        self.history.clear()


@dataclass
class SensorRecord:
    """单个传感器记录"""
    sensor_name: str = ""
    raw_timestamp: float = 0.0
    raw_data: Dict[str, Any] = field(default_factory=dict)
    processed_result: Dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0
    status: str = "ok"


@dataclass
class FusionStepRecord:
    """单帧融合步骤记录"""
    frame_id: int = 0
    timestamp: float = 0.0
    sensors: List[SensorRecord] = field(default_factory=list)

    stereo_has_obstacle: bool = False
    stereo_distance: float = -1.0
    stereo_confidence: float = 0.0
    stereo_source: str = "none"

    fusion_has_obstacle: bool = False
    fusion_distance: float = -1.0
    fusion_angle: float = 0.0
    fusion_confidence: float = 0.0
    fusion_source: str = "none"
    fusion_strategy: str = "none"
    fusion_weight_radar: float = 0.0
    fusion_weight_vision: float = 0.0

    ultrasonic_distance: float = -1.0
    ultrasonic_level: str = "safe"
    ultrasonic_message: str = ""

    imu_motion_compensated: bool = False
    imu_confidence: float = 0.0
    imu_contribution: float = 0.0
    flow_contribution: float = 0.0

    accel_approach_speed: float = 0.0
    accel_approach_accel: float = 0.0
    accel_alert: bool = False
    accel_alert_message: str = ""

    decision_level: str = "safe"
    decision_source: str = "none"
    decision_conflict: bool = False
    decision_conflict_detail: str = ""
    decision_conflict_type: str = ""
    decision_hysteresis: bool = False
    action_taken: str = ""
    report_text: str = ""

    def summary_line(self) -> str:
        d = self
        parts = []
        if d.stereo_has_obstacle:
            parts.append(f"stereo:{d.stereo_distance:.1f}m")
        if d.fusion_has_obstacle:
            parts.append(f"fusion:{d.fusion_distance:.1f}m[{d.fusion_strategy}]")
        if d.ultrasonic_level != "safe":
            parts.append(f"us:{d.ultrasonic_distance:.1f}m[{d.ultrasonic_level}]")
        if d.imu_motion_compensated:
            parts.append(f"IMU:compensated")
        if d.accel_alert:
            parts.append(f"ACCEL:{d.accel_approach_speed:.1f}m/s")
        if not parts:
            parts.append("clear")
        conflict_mark = " *CFLT*" if d.decision_conflict else ""
        hyst_mark = " [H]" if d.decision_hysteresis else ""
        return f"[F#{d.frame_id:04d}] {d.decision_level.upper():8s}{conflict_mark}{hyst_mark} | {' | '.join(parts)}"

    def detail_text(self) -> str:
        d = self
        lines = [
            f"=== Frame #{d.frame_id:04d} @ {time.strftime('%H:%M:%S', time.localtime(d.timestamp))}.{int((d.timestamp%1)*1000):03d} ===",
            f"",
            f"  +-- D1 Stereo Depth ---------------------",
            f"  |  obstacle: {'YES' if d.stereo_has_obstacle else 'no'}",
            f"  |  distance: {d.stereo_distance:.2f}m",
            f"  |  confidence: {d.stereo_confidence:.2f}",
            f"  |  source: {d.stereo_source}",
            f"  +-- D2 Multimodal Fusion ----------------",
            f"  |  obstacle: {'YES' if d.fusion_has_obstacle else 'no'}",
            f"  |  distance: {d.fusion_distance:.2f}m",
            f"  |  angle: {d.fusion_angle:.1f}deg",
            f"  |  confidence: {d.fusion_confidence:.2f}",
            f"  |  strategy: {d.fusion_strategy}",
            f"  |  weights: radar={d.fusion_weight_radar:.0%} vision={d.fusion_weight_vision:.0%}",
            f"  |  source: {d.fusion_source}",
            f"  +-- D3 Ultrasonic -----------------------",
            f"  |  distance: {d.ultrasonic_distance:.2f}m",
            f"  |  level: {d.ultrasonic_level}",
            f"  |  msg: {d.ultrasonic_message or '(none)'}",
            f"  +-- D4 IMU-Flow -------------------------",
            f"  |  compensated: {'YES' if d.imu_motion_compensated else 'no'}",
            f"  |  IMU contrib: {d.imu_contribution:.0%}",
            f"  |  Flow contrib: {d.flow_contribution:.0%}",
            f"  |  confidence: {d.imu_confidence:.2f}",
        ]
        if d.accel_alert:
            lines.append(f"  +-- ACCEL Distance Rate ------------------")
            lines.append(f"  |  speed: {d.accel_approach_speed:.2f}m/s")
            lines.append(f"  |  accel: {d.accel_approach_accel:.2f}m/s2")
            lines.append(f"  |  alert: {d.accel_alert_message}")
        lines.append(f"  +-- [FINAL] -----------------------------")
        lines.append(f"     level: {d.decision_level.upper()}")
        lines.append(f"     source: {d.decision_source}")
        conflict_sym = "!! CONFLICT" if d.decision_conflict else "V agree"
        lines.append(f"     conflict: {conflict_sym}")
        if d.decision_conflict:
            lines.append(f"     conflict type: {d.decision_conflict_type}")
            lines.append(f"     conflict detail: {d.decision_conflict_detail}")
        if d.decision_hysteresis:
            lines.append(f"     hysteresis: active")
        lines.append(f"     action: {d.action_taken}")
        lines.append(f"     report: {d.report_text or '(none)'}")
        lines.append(f"")
        return '\n'.join(lines)

    def to_dict(self) -> dict:
        return {
            "frame_id": self.frame_id,
            "timestamp": self.timestamp,
            "sensors": [asdict(s) for s in self.sensors],
            "stereo": {
                "has_obstacle": self.stereo_has_obstacle,
                "distance": self.stereo_distance,
                "confidence": self.stereo_confidence,
                "source": self.stereo_source,
            },
            "fusion": {
                "has_obstacle": self.fusion_has_obstacle,
                "distance": self.fusion_distance,
                "angle": self.fusion_angle,
                "confidence": self.fusion_confidence,
                "source": self.fusion_source,
                "strategy": self.fusion_strategy,
                "weight_radar": self.fusion_weight_radar,
                "weight_vision": self.fusion_weight_vision,
            },
            "ultrasonic": {
                "distance": self.ultrasonic_distance,
                "level": self.ultrasonic_level,
                "message": self.ultrasonic_message,
            },
            "imu_flow": {
                "motion_compensated": self.imu_motion_compensated,
                "confidence": self.imu_confidence,
                "imu_contribution": self.imu_contribution,
                "flow_contribution": self.flow_contribution,
            },
            "acceleration": {
                "approach_speed": self.accel_approach_speed,
                "approach_accel": self.accel_approach_accel,
                "alert": self.accel_alert,
                "alert_message": self.accel_alert_message,
            },
            "decision": {
                "level": self.decision_level,
                "source": self.decision_source,
                "conflict": self.decision_conflict,
                "conflict_type": self.decision_conflict_type,
                "conflict_detail": self.decision_conflict_detail,
                "hysteresis": self.decision_hysteresis,
                "action_taken": self.action_taken,
                "report_text": self.report_text,
            },
        }


class FusionLogger:
    """四重融合日志记录器（含滚动写入和加速度预警）"""

    DEFAULT_MAX_BUFFER = 500

    def __init__(self, output_dir: str = None, verbose: bool = True,
                 max_buffer: int = DEFAULT_MAX_BUFFER, enable_file_log: bool = True):
        self.output_dir = output_dir or os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "logs"
        )
        os.makedirs(self.output_dir, exist_ok=True)
        self.verbose = verbose
        self.max_buffer = max_buffer
        self.enable_file_log = enable_file_log
        self.records: List[FusionStepRecord] = []
        self.lock = threading.Lock()

        self._log_file = None
        self._log_file_path = ""
        self._written_count = 0
        if self.enable_file_log:
            self._open_log_file()

        self.distance_tracker = DistanceTracker()
        self._prev_decision_level = "safe"
        self._decision_consecutive_count = 0
        self._hysteresis_threshold = 3

        self.total_frames = 0
        self.stereo_detections = 0
        self.fusion_detections = 0
        self.ultrasonic_warnings = 0
        self.imu_compensations = 0
        self.accel_alerts = 0
        self.conflicts = 0
        self.conflicts_by_type = {"danger_safe": 0, "danger_warning": 0, "warning_safe": 0}
        self.decisions = {"safe": 0, "caution": 0, "warning": 0, "danger": 0}
        self.start_time = time.time()

    def _open_log_file(self):
        ts = time.strftime('%Y%m%d_%H%M%S')
        self._log_file_path = os.path.join(self.output_dir, f"fusion_rolling_{ts}.jsonl")
        self._log_file = open(self._log_file_path, 'w', encoding='utf-8')
        self._written_count = 0

    def _write_record_to_file(self, record: FusionStepRecord):
        if not self._log_file:
            return
        try:
            entry = record.to_dict()
            self._log_file.write(json.dumps(entry, ensure_ascii=False) + '\n')
            self._log_file.flush()
            self._written_count += 1
        except Exception as e:
            pass

    def _roll_if_needed(self):
        """当文件超过约50MB时滚动"""
        if not self._log_file:
            return
        try:
            sz = self._log_file.tell()
            if sz > 50 * 1024 * 1024:
                self._log_file.close()
                self._open_log_file()
        except Exception:
            pass

    def log_frame(self, record: FusionStepRecord):
        with self.lock:
            self.records.append(record)
            self.total_frames += 1

            if record.stereo_has_obstacle:
                self.stereo_detections += 1
            if record.fusion_has_obstacle:
                self.fusion_detections += 1
            if record.ultrasonic_level != "safe":
                self.ultrasonic_warnings += 1
            if record.imu_motion_compensated:
                self.imu_compensations += 1
            if record.accel_alert:
                self.accel_alerts += 1
            if record.decision_conflict:
                self.conflicts += 1
                ct = record.decision_conflict_type
                if ct in self.conflicts_by_type:
                    self.conflicts_by_type[ct] += 1
            self.decisions[record.decision_level] = self.decisions.get(record.decision_level, 0) + 1

            self._write_record_to_file(record)

            if len(self.records) > self.max_buffer:
                excess = len(self.records) - self.max_buffer // 2
                self.records = self.records[excess:]

            self._roll_if_needed()

        if self.verbose:
            print(record.summary_line())

    def get_recent(self, n: int = 10) -> List[FusionStepRecord]:
        with self.lock:
            return self.records[-n:]

    def get_stats(self) -> dict:
        with self.lock:
            elapsed = time.time() - self.start_time
            return {
                "runtime_seconds": round(elapsed, 1),
                "total_frames": self.total_frames,
                "fps": round(self.total_frames / elapsed, 1) if elapsed > 0 else 0,
                "stereo_detection_rate": f"{self.stereo_detections}/{self.total_frames} ({self.stereo_detections/max(1,self.total_frames):.1%})",
                "fusion_detection_rate": f"{self.fusion_detections}/{self.total_frames} ({self.fusion_detections/max(1,self.total_frames):.1%})",
                "ultrasonic_warning_rate": f"{self.ultrasonic_warnings}/{self.total_frames} ({self.ultrasonic_warnings/max(1,self.total_frames):.1%})",
                "imu_compensation_rate": f"{self.imu_compensations}/{self.total_frames} ({self.imu_compensations/max(1,self.total_frames):.1%})",
                "accel_alert_rate": f"{self.accel_alerts}/{self.total_frames} ({self.accel_alerts/max(1,self.total_frames):.1%})",
                "conflict_rate": f"{self.conflicts}/{self.total_frames} ({self.conflicts/max(1,self.total_frames):.1%})",
                "conflicts_by_type": dict(self.conflicts_by_type),
                "decision_distribution": dict(self.decisions),
            }

    def export_json(self, filename: str = None) -> str:
        if filename is None:
            filename = f"fusion_log_{time.strftime('%Y%m%d_%H%M%S')}.json"
        filepath = os.path.join(self.output_dir, filename)
        with self.lock:
            data = {
                "metadata": {
                    "generated_at": time.strftime('%Y-%m-%d %H:%M:%S'),
                    "total_frames": self.total_frames,
                },
                "statistics": self.get_stats(),
                "records": [r.to_dict() for r in self.records],
            }
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"\n[LOGGER] log exported: {filepath}")
        return filepath

    def _border(self, inner_width=46):
        return "=" * (inner_width + 2)

    def print_report(self):
        stats = self.get_stats()
        dd = stats['decision_distribution']
        ct = stats.get('conflicts_by_type', {})

        lines = [
            "",
            self._border(58),
            "  Four-Source Fusion Report (full_nav)",
            self._border(58),
            f"  Runtime:     {stats['runtime_seconds']:>8.1f} s",
            f"  Frames:      {stats['total_frames']:>8d}",
            f"  Avg FPS:     {stats['fps']:>8.1f}",
            self._border(58),
            f"  D1 Stereo:    {stats['stereo_detection_rate']:<30s}",
            f"  D2 Fusion:    {stats['fusion_detection_rate']:<30s}",
            f"  D3 Ultrasonic:{stats['ultrasonic_warning_rate']:<30s}",
            f"  D4 IMU:       {stats['imu_compensation_rate']:<30s}",
            f"  ACCEL Alerts: {stats['accel_alert_rate']:<30s}",
            self._border(58),
            f"  Conflict Rate:{stats['conflict_rate']:<30s}",
        ]
        if ct:
            lines.append(f"  By type: danger-safe={ct.get('danger_safe',0)} "
                         f"danger-warning={ct.get('danger_warning',0)} "
                         f"warning-safe={ct.get('warning_safe',0)}")
        lines.append(self._border(58))
        lines.append(f"  Decisions: safe={dd.get('safe',0):<5} caution={dd.get('caution',0):<5} "
                     f"warning={dd.get('warning',0):<5} danger={dd.get('danger',0):<5}")
        lines.append(self._border(58))
        if self._log_file_path:
            lines.append(f"  Rolling log: {self._log_file_path}")
        lines.append("")
        print('\n'.join(lines))

    def close(self):
        with self.lock:
            if self._log_file:
                self._log_file.close()
                self._log_file = None


_logger_instance = None

def get_fusion_logger(output_dir: str = None, verbose: bool = True,
                      max_buffer: int = FusionLogger.DEFAULT_MAX_BUFFER,
                      enable_file_log: bool = True) -> FusionLogger:
    global _logger_instance
    if _logger_instance is None:
        _logger_instance = FusionLogger(
            output_dir=output_dir, verbose=verbose,
            max_buffer=max_buffer, enable_file_log=enable_file_log
        )
    return _logger_instance

def reset_fusion_logger():
    global _logger_instance
    if _logger_instance is not None:
        _logger_instance.close()
    _logger_instance = None


def _compute_risk(has_obstacle: bool, distance: float) -> str:
    """计算单个传感器的风险等级"""
    if not has_obstacle or distance <= 0:
        return "safe"
    if distance < 1.5:
        return "danger"
    if distance < 3.0:
        return "warning"
    if distance < 5.0:
        return "caution"
    return "safe"


def _detect_three_way_conflict(risk_labeled: list) -> Tuple[bool, str, str]:
    """
    三级冲突检测：danger/warning/safe 两两冲突

    Returns:
        (has_conflict, conflict_type, conflict_detail)
        conflict_type: "danger_safe" | "danger_warning" | "warning_safe" | ""
    """
    levels_set = set(r[1] for r in risk_labeled)
    level_groups = {}
    for src, level, _ in risk_labeled:
        level_groups.setdefault(level, []).append(src)

    conflicts = []

    if "danger" in levels_set and "safe" in levels_set:
        conflicts.append((
            "danger_safe",
            f"danger({','.join(level_groups['danger'])}) vs safe({','.join(level_groups['safe'])})"
        ))

    if "danger" in levels_set and "warning" in levels_set:
        conflicts.append((
            "danger_warning",
            f"danger({','.join(level_groups['danger'])}) vs warning({','.join(level_groups['warning'])})"
        ))

    if "warning" in levels_set and "safe" in levels_set:
        conflicts.append((
            "warning_safe",
            f"warning({','.join(level_groups['warning'])}) vs safe({','.join(level_groups['safe'])})"
        ))

    if conflicts:
        ctype_list = [c[0] for c in conflicts]
        detail_list = [c[1] for c in conflicts]
        return True, "+".join(ctype_list), "; ".join(detail_list)

    return False, "", ""


def make_fusion_decision(record: FusionStepRecord,
                         stereo_obs: list,
                         fusion_result,
                         u_result: dict,
                         imu_result,
                         logger: FusionLogger = None) -> None:
    """
    四级融合决策仲裁器（增强版）
    - 三级冲突检测：danger/warning/safe 两两冲突
    - 时间窗加速度预警
    - 滞后防抖（防边界震荡）
    """
    risk_labeled = []
    sources_active = []

    d1_risk = _compute_risk(record.stereo_has_obstacle, record.stereo_distance)
    risk_labeled.append(("D1_Stereo", d1_risk, record.stereo_distance))
    if record.stereo_has_obstacle:
        sources_active.append("D1")

    d2_risk = _compute_risk(record.fusion_has_obstacle, record.fusion_distance)
    risk_labeled.append(("D2_Fusion", d2_risk, record.fusion_distance))
    if record.fusion_has_obstacle:
        sources_active.append("D2")

    d3_risk = u_result.get("level", "safe") if u_result else "safe"
    risk_labeled.append(("D3_Ultrasonic", d3_risk, record.ultrasonic_distance))
    if d3_risk != "safe":
        sources_active.append("D3")

    d4_active = imu_result is not None and getattr(imu_result, 'motion_compensated', False)
    if d4_active:
        sources_active.append("D4")

    record.decision_source = "+".join(sources_active) if sources_active else "none"

    has_conflict, conflict_type, conflict_detail = _detect_three_way_conflict(risk_labeled)
    record.decision_conflict = has_conflict
    record.decision_conflict_type = conflict_type
    record.decision_conflict_detail = conflict_detail

    risk_order = {"danger": 4, "warning": 3, "caution": 2, "safe": 1}
    worst = "safe"
    for _, r, _ in risk_labeled:
        if risk_order.get(r, 0) > risk_order.get(worst, 0):
            worst = r

    if has_conflict and risk_order.get(worst, 0) <= risk_order.get("caution", 0):
        if "danger" in [r[1] for r in risk_labeled]:
            worst = "warning"
        elif "warning" in [r[1] for r in risk_labeled]:
            worst = "caution"

    if logger is not None:
        prev = logger._prev_decision_level
        if prev != "safe" and prev != worst:
            if worst == "safe":
                logger._decision_consecutive_count += 1
                if logger._decision_consecutive_count < logger._hysteresis_threshold:
                    worst = prev
                    record.decision_hysteresis = True
            else:
                logger._decision_consecutive_count = 0
        else:
            logger._decision_consecutive_count = 0
        logger._prev_decision_level = worst

    accel_key_distance = record.stereo_distance if record.stereo_has_obstacle else (
        record.fusion_distance if record.fusion_has_obstacle else -1.0
    )
    if logger is not None and accel_key_distance > 0:
        logger.distance_tracker.feed(accel_key_distance, record.timestamp)
        rate_info = logger.distance_tracker.get_rate()
        record.accel_approach_speed = rate_info["approach_speed_ms"]
        record.accel_approach_accel = rate_info["approach_accel_ms2"]
        record.accel_alert = rate_info["alert"]
        record.accel_alert_message = rate_info["message"]

        if rate_info["alert"]:
            a_level = rate_info["alert_level"]
            if risk_order.get(a_level, 0) > risk_order.get(worst, 0):
                worst = a_level
            if "ACCEL" not in [s for s, _, _ in risk_labeled]:
                risk_labeled.append(("ACCEL_Rate", a_level, accel_key_distance))

    record.decision_level = worst
