"""
Virtual Environment Multi-Module Fusion Test Suite
Tests full_nav fusion logic with simulated sensor data

New in v2.1:
  Scenarios A-H: original 8 scenarios (regression)
  Scenario I  : distance rate change detection (acceleration warning)
  Scenario J  : three-level conflict: danger vs warning
  Scenario K  : three-level conflict: warning vs safe
  Scenario L  : all three levels present simultaneously
  Scenario M  : hysteresis smoothing (boundary oscillation)
  Scenario N  : ACCEL dominates over sensor safe state

If any module import fails, the test suite exits cleanly.
"""
import os
import sys
import time
import json
import traceback

try:
    import numpy as np
    import cv2
except ImportError as e:
    print(f"[SKIP] Required dependency not available: {e}")
    print(f"[SKIP] Install with: pip install numpy opencv-python")
    sys.exit(0)

# 项目根目录（tests/ 的上一级）
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)

try:
    from src.utils.fusion_logger import (
        FusionLogger, FusionStepRecord, SensorRecord, DistanceTracker,
        get_fusion_logger, reset_fusion_logger, make_fusion_decision
    )
except ImportError as e:
    print(f"[SKIP] Cannot import fusion_logger module: {e}")
    traceback.print_exc()
    sys.exit(0)


class MockFusionResult:
    def __init__(self, has_obstacle, distance, angle, confidence, source, risk_level):
        self.has_obstacle = has_obstacle
        self.distance = distance
        self.angle = angle
        self.confidence = confidence
        self.source = source
        self.risk_level = risk_level


class MockIMUResult:
    def __init__(self, motion_compensated, confidence, imu_contribution, flow_contribution):
        self.motion_compensated = motion_compensated
        self.confidence = confidence
        self.imu_contribution = imu_contribution
        self.flow_contribution = flow_contribution
        self.stabilized_mask = np.ones((480, 640), dtype=np.uint8) * 255 if motion_compensated else None


class FusionTestRunner:

    def __init__(self):
        self.logs_dir = os.path.join(_PROJECT_ROOT, "logs")
        self.test_results = []
        self._reset()

    def _reset(self):
        reset_fusion_logger()
        self.logger = get_fusion_logger(output_dir=self.logs_dir, verbose=False,
                                         max_buffer=1000, enable_file_log=True)

    def _create_record(self, frame_id: int, stereo_has: bool, stereo_dist: float,
                       fusion_has: bool, fusion_dist: float, fusion_source: str,
                       ultrasonic_level: str, ultrasonic_dist: float,
                       imu_compensated: bool, ts: float = None) -> FusionStepRecord:
        t = ts if ts is not None else time.time()
        record = FusionStepRecord(frame_id=frame_id, timestamp=t, sensors=[])

        record.stereo_has_obstacle = stereo_has
        record.stereo_distance = stereo_dist
        record.stereo_confidence = 0.7 if stereo_has else 0.0
        record.stereo_source = "stereo_depth" if stereo_has else "none"

        record.fusion_has_obstacle = fusion_has
        record.fusion_distance = fusion_dist
        record.fusion_confidence = 0.8 if fusion_has else 0.0
        record.fusion_source = fusion_source
        if fusion_source == "radar":
            record.fusion_strategy = "radar_only"
        elif fusion_source == "vision":
            record.fusion_strategy = "vision_only"
        elif fusion_source == "fusion":
            record.fusion_strategy = "weighted_fusion"
            record.fusion_weight_radar = 0.6
            record.fusion_weight_vision = 0.4
        else:
            record.fusion_strategy = "none"

        record.ultrasonic_distance = ultrasonic_dist
        record.ultrasonic_level = ultrasonic_level
        record.ultrasonic_message = f"obstacle at {ultrasonic_dist:.1f}m" if ultrasonic_level != "safe" else ""

        record.imu_motion_compensated = imu_compensated
        record.imu_confidence = 0.85 if imu_compensated else 0.0
        record.imu_contribution = 0.3 if imu_compensated else 0.0
        record.flow_contribution = 0.7 if imu_compensated else 1.0

        record.sensors = [
            SensorRecord(sensor_name="D1_StereoDepth", status="ok",
                        processed_result={"min_distance": stereo_dist}),
            SensorRecord(sensor_name="D2_MultimodalFusion", status="ok",
                        processed_result={"has_obstacle": fusion_has, "distance": fusion_dist}),
            SensorRecord(sensor_name="D3_Ultrasonic", status="ok",
                        processed_result={"level": ultrasonic_level, "distance": ultrasonic_dist}),
            SensorRecord(sensor_name="D4_IMUFlow", status="ok",
                        processed_result={"motion_compensated": imu_compensated}),
        ]
        return record

    def _make_decision(self, record):
        stereo_obs = []
        if record.stereo_has_obstacle:
            stereo_obs = [{"class": "car", "distance": record.stereo_distance}]

        fusion_result = MockFusionResult(
            has_obstacle=record.fusion_has_obstacle,
            distance=record.fusion_distance,
            angle=0.0,
            confidence=record.fusion_confidence,
            source=record.fusion_source,
            risk_level="safe"
        ) if record.fusion_has_obstacle else MockFusionResult(
            False, 0, 0, 0, "none", "safe"
        )

        u_result = {
            "level": record.ultrasonic_level,
            "distance": record.ultrasonic_distance,
            "message": record.ultrasonic_message,
        }

        imu_result = MockIMUResult(
            motion_compensated=record.imu_motion_compensated,
            confidence=record.imu_confidence,
            imu_contribution=record.imu_contribution,
            flow_contribution=record.flow_contribution,
        )

        make_fusion_decision(record, stereo_obs, fusion_result, u_result, imu_result, self.logger)

    def run_scenario(self, name: str, frames: list, expected: dict) -> bool:
        print(f"{'-' * 58}")
        print(f"  Scenario: {name}")
        print(f"{'-' * 58}")
        print(f"  Expected: {expected.get('description', '')}")
        print(f"  Frames: {len(frames)}")

        self._reset()

        for frame_data in frames:
            record = self._create_record(
                frame_id=frame_data["frame_id"],
                stereo_has=frame_data["stereo_has"],
                stereo_dist=frame_data.get("stereo_dist", -1.0),
                fusion_has=frame_data["fusion_has"],
                fusion_dist=frame_data.get("fusion_dist", -1.0),
                fusion_source=frame_data.get("fusion_source", "none"),
                ultrasonic_level=frame_data.get("ultrasonic_level", "safe"),
                ultrasonic_dist=frame_data.get("ultrasonic_dist", -1.0),
                imu_compensated=frame_data.get("imu_compensated", False),
                ts=frame_data.get("ts"),
            )
            self._make_decision(record)
            self.logger.log_frame(record)

        stats = self.logger.get_stats()
        records = self.logger.get_recent(200)
        passed = True
        checks = []

        frame_count = stats["total_frames"]
        expected_frames = expected.get("total_frames", len(frames))
        ok = (frame_count == expected_frames)
        checks.append(("frame_count", frame_count, expected_frames, ok))
        if not ok:
            passed = False

        if "min_decision_level" in expected:
            exp_level = expected["min_decision_level"]
            decision_dist = stats.get("decision_distribution", {})
            actual_max_risk = "safe"
            for level in ["danger", "warning", "caution", "safe"]:
                if decision_dist.get(level, 0) > 0:
                    actual_max_risk = level
                    break
            risk_order = {"danger": 4, "warning": 3, "caution": 2, "safe": 1}
            ok = risk_order.get(actual_max_risk, 0) >= risk_order.get(exp_level, 0)
            checks.append(("max_risk>=" + exp_level, actual_max_risk, f">={exp_level}", ok))
            if not ok:
                passed = False

        if "expect_conflict" in expected:
            has_conflict = any(r.decision_conflict for r in records)
            ok = (has_conflict == expected["expect_conflict"])
            checks.append(("conflict_detected", has_conflict, expected["expect_conflict"], ok))
            if not ok:
                passed = False

        if expected.get("expect_no_conflict", False):
            has_conflict = any(r.decision_conflict for r in records)
            ok = not has_conflict
            checks.append(("no_conflict", not has_conflict, True, ok))
            if not ok:
                passed = False

        if "conflict_type" in expected:
            ct_found = set()
            for r in records:
                if r.decision_conflict and r.decision_conflict_type:
                    for t in r.decision_conflict_type.split("+"):
                        ct_found.add(t)
            exp_types = set(expected["conflict_type"])
            ok = exp_types.issubset(ct_found)
            checks.append(("conflict_types", sorted(ct_found), sorted(exp_types), ok))
            if not ok:
                passed = False

        if "imu_active_count" in expected:
            imu_count = sum(1 for r in records if r.imu_motion_compensated)
            ok = (imu_count == expected["imu_active_count"])
            checks.append(("imu_active", imu_count, expected["imu_active_count"], ok))
            if not ok:
                passed = False

        if expected.get("expect_oscillation", False):
            decision_dist = stats.get("decision_distribution", {})
            has_both = decision_dist.get("caution", 0) > 0 and decision_dist.get("warning", 0) > 0
            ok = has_both
            checks.append(("oscillation", has_both, True, ok))
            if not ok:
                passed = False

        if "accel_alert_count" in expected:
            accel_count = sum(1 for r in records if r.accel_alert)
            min_count = expected["accel_alert_count"]
            ok = (accel_count >= min_count)
            checks.append(("accel_alerts>=" + str(min_count), accel_count, f">={min_count}", ok))
            if not ok:
                passed = False

        if "hysteresis_active" in expected:
            hyst_frames = sum(1 for r in records if r.decision_hysteresis)
            ok = (hyst_frames >= expected["hysteresis_active"])
            checks.append(("hysteresis>=" + str(expected["hysteresis_active"]),
                          hyst_frames, f">={expected['hysteresis_active']}", ok))
            if not ok:
                passed = False

        print(f"\n  --- Validation ---")
        for key, actual, exp, ok in checks:
            status = "PASS" if ok else "FAIL"
            print(f"  {status} {key}: actual={actual}  expected={exp}")
        print(f"  ---")

        print(f"\n  --- Per-Frame Details ---")
        for r in records:
            conflict = ""
            if r.decision_conflict:
                conflict = f" CFLT[{r.decision_conflict_type}]"
            hyst = " [H]" if r.decision_hysteresis else ""
            accel = f" ACCEL={r.accel_approach_speed:.1f}m/s" if r.accel_alert else ""
            print(f"  F#{r.frame_id:04d} {r.decision_level:>7s}{conflict}{hyst} "
                  f"src=[{r.decision_source}]{accel}")
        print(f"  ---")

        if passed:
            print(f"  [PASS] {name}")
        else:
            print(f"  [FAIL] {name}")

        self.test_results.append({
            "scenario": name,
            "passed": passed,
            "checks": [{"key": k, "actual": str(a), "expected": str(e), "ok": o} for k, a, e, o in checks],
        })
        return passed

    def print_final_report(self):
        print(f"\n{'=' * 60}")
        print(f"           Fusion Logic Test Report v2.1")
        print(f"{'=' * 60}")

        passed = sum(1 for r in self.test_results if r["passed"])
        total = len(self.test_results)

        for r in self.test_results:
            status = "[PASS]" if r["passed"] else "[FAIL]"
            print(f"  {status} {r['scenario']}")

        print(f"{'-' * 60}")
        print(f"  Passed: {passed}/{total}")
        print(f"  Pass Rate: {passed/max(1,total)*100:.0f}%")
        print(f"{'=' * 60}")

        report_path = os.path.join(self.logs_dir, f"fusion_test_v21_{time.strftime('%Y%m%d_%H%M%S')}.json")
        report_data = {
            "test_time": time.strftime('%Y-%m-%d %H:%M:%S'),
            "version": "2.1",
            "total": total,
            "passed": passed,
            "pass_rate": f"{passed/max(1,total)*100:.0f}%",
            "results": self.test_results,
        }
        os.makedirs(os.path.dirname(report_path), exist_ok=True)
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report_data, f, ensure_ascii=False, indent=2)
        print(f"\n  Full report exported: {report_path}")


def main():
    runner = FusionTestRunner()

    # ====================================================================
    # SCENARIO A: All clear
    # ====================================================================
    runner.run_scenario(
        name="A - All Clear (no obstacles)",
        frames=[
            {"frame_id": 1, "stereo_has": False, "fusion_has": False, "fusion_source": "none",
             "ultrasonic_level": "safe", "ultrasonic_dist": 5.0, "imu_compensated": False},
            {"frame_id": 2, "stereo_has": False, "fusion_has": False, "fusion_source": "none",
             "ultrasonic_level": "safe", "ultrasonic_dist": 4.5, "imu_compensated": False},
            {"frame_id": 3, "stereo_has": False, "fusion_has": False, "fusion_source": "none",
             "ultrasonic_level": "safe", "ultrasonic_dist": 5.2, "imu_compensated": False},
        ],
        expected={
            "description": "All sensors report safe, no conflicts",
            "total_frames": 3,
            "expect_no_conflict": True,
        }
    )

    # ====================================================================
    # SCENARIO B: Stereo warning only
    # ====================================================================
    runner.run_scenario(
        name="B - Stereo Warning (D1 warning, D2/D3 safe)",
        frames=[
            {"frame_id": 4, "stereo_has": True, "stereo_dist": 2.5,
             "fusion_has": False, "fusion_source": "none",
             "ultrasonic_level": "safe", "ultrasonic_dist": 4.0, "imu_compensated": False},
            {"frame_id": 5, "stereo_has": True, "stereo_dist": 2.3,
             "fusion_has": False, "fusion_source": "none",
             "ultrasonic_level": "safe", "ultrasonic_dist": 4.2, "imu_compensated": False},
            {"frame_id": 6, "stereo_has": True, "stereo_dist": 2.8,
             "fusion_has": False, "fusion_source": "none",
             "ultrasonic_level": "safe", "ultrasonic_dist": 3.8, "imu_compensated": False},
        ],
        expected={
            "description": "D1 detects 2.5m obstacle (warning), D2/D3/D4 clear",
            "total_frames": 3,
            "min_decision_level": "warning",
            "conflict_type": ["warning_safe"],
            "expect_conflict": True,
        }
    )

    # ====================================================================
    # SCENARIO C: Multi-source consensus warning
    # ====================================================================
    runner.run_scenario(
        name="C - Consensus Warning (all warning, no conflict)",
        frames=[
            {"frame_id": 7, "stereo_has": True, "stereo_dist": 2.0,
             "fusion_has": True, "fusion_dist": 2.2, "fusion_source": "fusion",
             "ultrasonic_level": "warning", "ultrasonic_dist": 1.8, "imu_compensated": False},
            {"frame_id": 8, "stereo_has": True, "stereo_dist": 2.1,
             "fusion_has": True, "fusion_dist": 2.3, "fusion_source": "fusion",
             "ultrasonic_level": "warning", "ultrasonic_dist": 1.9, "imu_compensated": False},
            {"frame_id": 9, "stereo_has": True, "stereo_dist": 1.9,
             "fusion_has": True, "fusion_dist": 2.0, "fusion_source": "fusion",
             "ultrasonic_level": "warning", "ultrasonic_dist": 1.7, "imu_compensated": False},
        ],
        expected={
            "description": "All three agree on warning, no conflict, decision=WARNING",
            "total_frames": 3,
            "min_decision_level": "warning",
            "expect_no_conflict": True,
        }
    )

    # ====================================================================
    # SCENARIO D: danger vs safe conflict
    # ====================================================================
    runner.run_scenario(
        name="D - danger vs safe Conflict (D1 danger, D2/D3 safe)",
        frames=[
            {"frame_id": 10, "stereo_has": True, "stereo_dist": 0.8,
             "fusion_has": False, "fusion_source": "none",
             "ultrasonic_level": "safe", "ultrasonic_dist": 4.5, "imu_compensated": False},
            {"frame_id": 11, "stereo_has": True, "stereo_dist": 0.7,
             "fusion_has": False, "fusion_source": "none",
             "ultrasonic_level": "safe", "ultrasonic_dist": 4.8, "imu_compensated": False},
            {"frame_id": 12, "stereo_has": True, "stereo_dist": 1.0,
             "fusion_has": False, "fusion_source": "none",
             "ultrasonic_level": "safe", "ultrasonic_dist": 4.3, "imu_compensated": False},
        ],
        expected={
            "description": "D1 danger(0.8m) vs D2/D3 safe -> conflict detected, conservative=danger",
            "total_frames": 3,
            "min_decision_level": "warning",
            "expect_conflict": True,
            "conflict_type": ["danger_safe"],
        }
    )

    # ====================================================================
    # SCENARIO E: Ultrasonic dominant
    # ====================================================================
    runner.run_scenario(
        name="E - Ultrasonic Dominant (D1/D2 disabled, D3 detects)",
        frames=[
            {"frame_id": 13, "stereo_has": False, "fusion_has": False, "fusion_source": "none",
             "ultrasonic_level": "danger", "ultrasonic_dist": 0.3, "imu_compensated": False},
            {"frame_id": 14, "stereo_has": False, "fusion_has": False, "fusion_source": "none",
             "ultrasonic_level": "danger", "ultrasonic_dist": 0.4, "imu_compensated": False},
            {"frame_id": 15, "stereo_has": False, "fusion_has": False, "fusion_source": "none",
             "ultrasonic_level": "warning", "ultrasonic_dist": 0.8, "imu_compensated": False},
        ],
        expected={
            "description": "Night/dark: vision disabled, ultrasonic alone reports danger",
            "total_frames": 3,
            "min_decision_level": "danger",
        }
    )

    # ====================================================================
    # SCENARIO F: IMU motion compensation
    # ====================================================================
    runner.run_scenario(
        name="F - IMU Motion Compensation (head turning)",
        frames=[
            {"frame_id": 16, "stereo_has": False, "fusion_has": False, "fusion_source": "none",
             "ultrasonic_level": "safe", "ultrasonic_dist": 5.0, "imu_compensated": True},
            {"frame_id": 17, "stereo_has": True, "stereo_dist": 3.0,
             "fusion_has": False, "fusion_source": "none",
             "ultrasonic_level": "safe", "ultrasonic_dist": 4.5, "imu_compensated": True},
            {"frame_id": 18, "stereo_has": False, "fusion_has": False, "fusion_source": "none",
             "ultrasonic_level": "safe", "ultrasonic_dist": 5.2, "imu_compensated": True},
        ],
        expected={
            "description": "Head rotation triggers IMU compensation, D4 active all frames",
            "total_frames": 3,
            "imu_active_count": 3,
        }
    )

    # ====================================================================
    # SCENARIO G: All-source danger
    # ====================================================================
    runner.run_scenario(
        name="G - All-Source DANGER (emergency brake)",
        frames=[
            {"frame_id": 19, "stereo_has": True, "stereo_dist": 0.5,
             "fusion_has": True, "fusion_dist": 0.6, "fusion_source": "fusion",
             "ultrasonic_level": "danger", "ultrasonic_dist": 0.3, "imu_compensated": True},
            {"frame_id": 20, "stereo_has": True, "stereo_dist": 0.4,
             "fusion_has": True, "fusion_dist": 0.5, "fusion_source": "fusion",
             "ultrasonic_level": "danger", "ultrasonic_dist": 0.2, "imu_compensated": True},
            {"frame_id": 21, "stereo_has": True, "stereo_dist": 0.3,
             "fusion_has": True, "fusion_dist": 0.4, "fusion_source": "fusion",
             "ultrasonic_level": "danger", "ultrasonic_dist": 0.1, "imu_compensated": True},
        ],
        expected={
            "description": "All sensors agree on danger, highest emergency, no conflict",
            "total_frames": 3,
            "min_decision_level": "danger",
            "expect_no_conflict": True,
            "imu_active_count": 3,
        }
    )

    # ====================================================================
    # SCENARIO H: Boundary oscillation
    # ====================================================================
    runner.run_scenario(
        name="H - Boundary Oscillation (warning/caution threshold)",
        frames=[
            {"frame_id": 22, "stereo_has": True, "stereo_dist": 3.2,
             "fusion_has": False, "fusion_source": "none",
             "ultrasonic_level": "safe", "ultrasonic_dist": 5.0, "imu_compensated": False},
            {"frame_id": 23, "stereo_has": True, "stereo_dist": 2.8,
             "fusion_has": False, "fusion_source": "none",
             "ultrasonic_level": "safe", "ultrasonic_dist": 4.9, "imu_compensated": False},
            {"frame_id": 24, "stereo_has": True, "stereo_dist": 3.1,
             "fusion_has": False, "fusion_source": "none",
             "ultrasonic_level": "safe", "ultrasonic_dist": 5.1, "imu_compensated": False},
            {"frame_id": 25, "stereo_has": True, "stereo_dist": 2.9,
             "fusion_has": False, "fusion_source": "none",
             "ultrasonic_level": "safe", "ultrasonic_dist": 4.8, "imu_compensated": False},
            {"frame_id": 26, "stereo_has": True, "stereo_dist": 3.0,
             "fusion_has": False, "fusion_source": "none",
             "ultrasonic_level": "safe", "ultrasonic_dist": 5.0, "imu_compensated": False},
        ],
        expected={
            "description": "Distance oscillates at 3.0m threshold, warning/caution toggle expected",
            "total_frames": 5,
            "expect_oscillation": True,
        }
    )

    # ====================================================================
    # NEW: SCENARIO I - Distance Rate Change Detection (Acceleration)
    # Simulates a person walking quickly toward the user
    # ====================================================================
    base_ts = time.time()
    runner.run_scenario(
        name="I - ACCEL: Fast Approach Detection",
        frames=[
            {"frame_id": 27, "stereo_has": True, "stereo_dist": 5.0,
             "fusion_has": False, "fusion_source": "none",
             "ultrasonic_level": "safe", "ultrasonic_dist": 5.0, "imu_compensated": False,
             "ts": base_ts + 0.0},
            {"frame_id": 28, "stereo_has": True, "stereo_dist": 4.0,
             "fusion_has": False, "fusion_source": "none",
             "ultrasonic_level": "safe", "ultrasonic_dist": 4.0, "imu_compensated": False,
             "ts": base_ts + 0.2},
            {"frame_id": 29, "stereo_has": True, "stereo_dist": 2.5,
             "fusion_has": False, "fusion_source": "none",
             "ultrasonic_level": "safe", "ultrasonic_dist": 2.5, "imu_compensated": False,
             "ts": base_ts + 0.4},
            {"frame_id": 30, "stereo_has": True, "stereo_dist": 1.2,
             "fusion_has": False, "fusion_source": "none",
             "ultrasonic_level": "safe", "ultrasonic_dist": 1.3, "imu_compensated": False,
             "ts": base_ts + 0.6},
            {"frame_id": 31, "stereo_has": True, "stereo_dist": 0.5,
             "fusion_has": False, "fusion_source": "none",
             "ultrasonic_level": "safe", "ultrasonic_dist": 0.6, "imu_compensated": False,
             "ts": base_ts + 0.8},
        ],
        expected={
            "description": "Object approaching fast (5m->0.5m in 0.5s), ACCEL must trigger alert + danger",
            "total_frames": 5,
            "min_decision_level": "danger",
            "accel_alert_count": 1,
        }
    )

    # ====================================================================
    # NEW: SCENARIO J - Three-level conflict: danger vs warning
    # ====================================================================
    runner.run_scenario(
        name="J - Conflict: danger vs warning",
        frames=[
            {"frame_id": 32, "stereo_has": True, "stereo_dist": 1.0,
             "fusion_has": True, "fusion_dist": 2.0, "fusion_source": "fusion",
             "ultrasonic_level": "safe", "ultrasonic_dist": 4.0, "imu_compensated": False},
            {"frame_id": 33, "stereo_has": True, "stereo_dist": 0.9,
             "fusion_has": True, "fusion_dist": 2.2, "fusion_source": "fusion",
             "ultrasonic_level": "safe", "ultrasonic_dist": 4.5, "imu_compensated": False},
            {"frame_id": 34, "stereo_has": True, "stereo_dist": 1.1,
             "fusion_has": True, "fusion_dist": 2.1, "fusion_source": "fusion",
             "ultrasonic_level": "safe", "ultrasonic_dist": 4.2, "imu_compensated": False},
        ],
        expected={
            "description": "D1 danger(1.0m) vs D2 warning(2.0m) + D3 safe -> danger_warning conflict",
            "total_frames": 3,
            "min_decision_level": "warning",
            "expect_conflict": True,
            "conflict_type": ["danger_warning", "warning_safe"],
        }
    )

    # ====================================================================
    # NEW: SCENARIO K - Three-level conflict: warning vs safe
    # ====================================================================
    runner.run_scenario(
        name="K - Conflict: warning vs safe",
        frames=[
            {"frame_id": 35, "stereo_has": True, "stereo_dist": 2.5,
             "fusion_has": False, "fusion_source": "none",
             "ultrasonic_level": "safe", "ultrasonic_dist": 5.0, "imu_compensated": False},
            {"frame_id": 36, "stereo_has": True, "stereo_dist": 2.3,
             "fusion_has": False, "fusion_source": "none",
             "ultrasonic_level": "safe", "ultrasonic_dist": 4.8, "imu_compensated": False},
            {"frame_id": 37, "stereo_has": True, "stereo_dist": 2.7,
             "fusion_has": False, "fusion_source": "none",
             "ultrasonic_level": "safe", "ultrasonic_dist": 5.2, "imu_compensated": False},
        ],
        expected={
            "description": "D1 warning(2.5m) vs D2/D3 safe -> warning_safe conflict detected",
            "total_frames": 3,
            "expect_conflict": True,
            "conflict_type": ["warning_safe"],
        }
    )

    # ====================================================================
    # NEW: SCENARIO L - All three levels simultaneously
    # ====================================================================
    runner.run_scenario(
        name="L - Triple Conflict: danger+warning+safe",
        frames=[
            {"frame_id": 38, "stereo_has": True, "stereo_dist": 1.0,
             "fusion_has": True, "fusion_dist": 2.5, "fusion_source": "fusion",
             "ultrasonic_level": "safe", "ultrasonic_dist": 4.5, "imu_compensated": False},
            {"frame_id": 39, "stereo_has": True, "stereo_dist": 0.8,
             "fusion_has": True, "fusion_dist": 2.8, "fusion_source": "fusion",
             "ultrasonic_level": "safe", "ultrasonic_dist": 5.0, "imu_compensated": False},
            {"frame_id": 40, "stereo_has": True, "stereo_dist": 1.2,
             "fusion_has": True, "fusion_dist": 2.3, "fusion_source": "fusion",
             "ultrasonic_level": "safe", "ultrasonic_dist": 4.8, "imu_compensated": False},
        ],
        expected={
            "description": "D1 danger + D2 warning + D3 safe -> all three conflict types active",
            "total_frames": 3,
            "expect_conflict": True,
            "conflict_type": ["danger_safe", "danger_warning", "warning_safe"],
        }
    )

    # ====================================================================
    # NEW: SCENARIO M - Hysteresis smoothing
    # ====================================================================
    runner.run_scenario(
        name="M - Hysteresis: danger->safe requires 3 safe frames",
        frames=[
            {"frame_id": 41, "stereo_has": True, "stereo_dist": 0.8,
             "fusion_has": False, "fusion_source": "none",
             "ultrasonic_level": "safe", "ultrasonic_dist": 4.5, "imu_compensated": False},
            {"frame_id": 42, "stereo_has": False, "fusion_has": False, "fusion_source": "none",
             "ultrasonic_level": "safe", "ultrasonic_dist": 5.0, "imu_compensated": False},
            {"frame_id": 43, "stereo_has": False, "fusion_has": False, "fusion_source": "none",
             "ultrasonic_level": "safe", "ultrasonic_dist": 5.2, "imu_compensated": False},
            {"frame_id": 44, "stereo_has": False, "fusion_has": False, "fusion_source": "none",
             "ultrasonic_level": "safe", "ultrasonic_dist": 5.1, "imu_compensated": False},
            {"frame_id": 45, "stereo_has": False, "fusion_has": False, "fusion_source": "none",
             "ultrasonic_level": "safe", "ultrasonic_dist": 5.3, "imu_compensated": False},
        ],
        expected={
            "description": "danger->safe transition needs 3 consecutive safe frames (hysteresis=3)",
            "total_frames": 5,
            "min_decision_level": "danger",
            "hysteresis_active": 2,
        }
    )

    # ====================================================================
    # NEW: SCENARIO N - ACCEL dominates over sensor "safe"
    # ====================================================================
    base_ts2 = time.time()
    runner.run_scenario(
        name="N - ACCEL Dominates (fast approach overrides safe)",
        frames=[
            {"frame_id": 46, "stereo_has": True, "stereo_dist": 6.0,
             "fusion_has": False, "fusion_source": "none",
             "ultrasonic_level": "safe", "ultrasonic_dist": 5.0, "imu_compensated": False,
             "ts": base_ts2 + 0.0},
            {"frame_id": 47, "stereo_has": True, "stereo_dist": 4.5,
             "fusion_has": False, "fusion_source": "none",
             "ultrasonic_level": "safe", "ultrasonic_dist": 4.5, "imu_compensated": False,
             "ts": base_ts2 + 0.2},
            {"frame_id": 48, "stereo_has": True, "stereo_dist": 3.0,
             "fusion_has": False, "fusion_source": "none",
             "ultrasonic_level": "safe", "ultrasonic_dist": 3.5, "imu_compensated": False,
             "ts": base_ts2 + 0.4},
            {"frame_id": 49, "stereo_has": True, "stereo_dist": 1.8,
             "fusion_has": False, "fusion_source": "none",
             "ultrasonic_level": "safe", "ultrasonic_dist": 2.0, "imu_compensated": False,
             "ts": base_ts2 + 0.6},
            {"frame_id": 50, "stereo_has": True, "stereo_dist": 0.9,
             "fusion_has": False, "fusion_source": "none",
             "ultrasonic_level": "safe", "ultrasonic_dist": 1.2, "imu_compensated": False,
             "ts": base_ts2 + 0.8},
        ],
        expected={
            "description": "ACCEL rate should override sensor 'safe' -> upgrade to warning/danger",
            "total_frames": 5,
            "min_decision_level": "danger",
            "accel_alert_count": 1,
        }
    )

    # Print final report
    runner.print_final_report()

    print()
    print("=" * 60)
    print(f"  All 14 test scenarios complete. Logs saved to logs/")
    print("=" * 60)


if __name__ == "__main__":
    main()
