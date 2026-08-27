"""
AI Glasses 导盲设备系统 主入口
目标产物：单USB双目相机导盲设备

运行模式：
  stereo      双目深度检测（默认）- 双目相机 + 深度图 + YOLO双路检测 + 3D距离播报
  detection   基础物体检测 - 单目YOLO + 语音播报
  full_nav    完整导航模式 - 语音指令 + 路线规划 + 多模态融合避障
  nav_master  状态机导航 - NavigationMaster状态机 + IMU光流融合
  voice_plan  语音规划模式 - ASR语音输入 → RoutePlanner → TTS导航
  navigation  Web导航服务 - Flask + 高德地图API
  websocket   WebSocket服务 - ESP32视频推流
"""
import os
import sys
import argparse

def _load_env():
    """加载 .env 文件"""
    env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.env')
    if os.path.exists(env_path):
        with open(env_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#') and '=' in line:
                    key, val = line.split('=', 1)
                    os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))

_load_env()

def run_detection():
    """基础物体检测模式（单目摄像头）"""
    from src.detector.yolo_detector import YoloDetector
    from src.config.detector_config import MODEL_PATH, INFERENCE_CONFIG

    detector = YoloDetector(MODEL_PATH)
    detector.detect(
        source=INFERENCE_CONFIG["source"],
        show=INFERENCE_CONFIG["show"],
        conf=INFERENCE_CONFIG["confidence"],
        imgsz=INFERENCE_CONFIG["image_size"],
        device=INFERENCE_CONFIG["device"],
        broadcast_interval=INFERENCE_CONFIG["broadcast_interval"],
        frame_skip=INFERENCE_CONFIG["frame_skip"]
    )

def run_stereo_depth():
    """双目深度检测模式（默认）"""
    from src.detector import StereoDetector
    from src.detection import MultimodalFusion, get_fusion
    from src.config.detector_config import STEREO_CONFIG
    from src.utils.tts_engine import tts_speak

    detector = StereoDetector(
        model_path=STEREO_CONFIG["model_path"],
        cam_id=STEREO_CONFIG["cam_id"],
        resolution=STEREO_CONFIG["resolution"],
        conf=STEREO_CONFIG["confidence"],
        imgsz=STEREO_CONFIG["image_size"],
        speak_interval=STEREO_CONFIG["speak_interval"],
        use_rectify=STEREO_CONFIG["use_rectify"]
    )
    detector.set_tts_callback(lambda text: tts_speak(text))
    detector.run(show=STEREO_CONFIG["show"])

def run_full_navigation():
    """完整导航模式 - 双目检测 + 多模态融合 + 超声波避障 + IMU光流"""
    import cv2
    import time
    from src.detector import StereoDetector
    from src.detection import MultimodalFusion, get_ultrasonic_detector
    from src.navigation import get_imu_flow_fusion
    from src.config.detector_config import STEREO_CONFIG
    from src.utils.tts_engine import tts_speak
    from src.utils.fusion_logger import (
        FusionLogger, FusionStepRecord, SensorRecord, get_fusion_logger, reset_fusion_logger,
        make_fusion_decision
    )

    reset_fusion_logger()
    logger = get_fusion_logger(verbose=True)

    detector = StereoDetector(
        model_path=STEREO_CONFIG["model_path"],
        cam_id=STEREO_CONFIG["cam_id"],
        resolution=STEREO_CONFIG["resolution"],
        conf=STEREO_CONFIG["confidence"],
        imgsz=STEREO_CONFIG["image_size"],
        speak_interval=STEREO_CONFIG["speak_interval"],
        use_rectify=STEREO_CONFIG["use_rectify"]
    )
    detector.set_tts_callback(lambda text: tts_speak(text))

    fusion = MultimodalFusion()
    ultrasonic = get_ultrasonic_detector()
    imu_flow = get_imu_flow_fusion()

    print("[FULL_NAV] ╔══════════════════════════════════════════╗")
    print("[FULL_NAV] ║  完整导航模式 (四重融合 + 日志埋点)  ║")
    print("[FULL_NAV] ║  D1 双目深度 | D2 多模态融合        ║")
    print("[FULL_NAV] ║  D3 超声波   | D4 IMU光流          ║")
    print("[FULL_NAV] ╚══════════════════════════════════════════╝")
    print("[FULL_NAV] 按 Q 退出 | 日志输出: logs/")
    print()

    detector.running = True
    last_report = 0.0
    last_ultrasonic = 0.0
    frame_id = 0

    try:
        while detector.running:
            frame_id += 1
            t0 = time.time()

            # ═══════════════════════════════════════════
            # 初始化本帧日志记录
            # ═══════════════════════════════════════════
            record = FusionStepRecord(
                frame_id=frame_id,
                timestamp=t0,
                sensors=[]
            )

            # ═══════════════════════════════════════════
            # D1 & D2: 双目检测 + 多模态融合
            # ═══════════════════════════════════════════
            result = detector.process_frame()
            if not result:
                time.sleep(0.1)
                continue

            now = time.time()
            report = result.get("report_text", "")
            obstacles = result.get("obstacles", [])

            # D1 记录: 双目检测结果
            t_d1_start = time.time()
            stereo_obs = []
            stereo_min_dist = -1.0
            for obs in obstacles:
                cls_name, color, distance, bbox = obs
                stereo_obs.append({
                    "class": cls_name,
                    "color": color,
                    "distance": distance,
                    "bbox": bbox,
                })
                if distance > 0 and (stereo_min_dist < 0 or distance < stereo_min_dist):
                    stereo_min_dist = distance
            stereo_has = len(stereo_obs) > 0

            record.stereo_has_obstacle = stereo_has
            record.stereo_distance = stereo_min_dist
            record.stereo_confidence = 0.7 if stereo_has else 0.0
            record.stereo_source = "stereo_depth" if stereo_has else "none"
            record.sensors.append(SensorRecord(
                sensor_name="D1_StereoDepth",
                raw_timestamp=t_d1_start,
                raw_data={"obstacle_count": len(stereo_obs)},
                processed_result={"obstacles": stereo_obs, "min_distance": stereo_min_dist},
                latency_ms=(time.time() - t_d1_start) * 1000,
                status="ok" if stereo_has else "ok",
            ))

            # D2 记录: 多模态融合
            depth_3d = result.get("depth_3d")
            combined = result.get("combined_view")
            fusion_result = None
            if combined is not None:
                left_w = combined.shape[1] // 2
                left_frame = combined[:, :left_w]

                t_d2_start = time.time()
                fusion_result = fusion.fuse(left_frame)
                record.sensors.append(SensorRecord(
                    sensor_name="D2_MultimodalFusion",
                    raw_timestamp=t_d2_start,
                    raw_data={"frame_shape": left_frame.shape},
                    processed_result={
                        "has_obstacle": fusion_result.has_obstacle,
                        "distance": fusion_result.distance,
                        "angle": fusion_result.angle,
                        "confidence": fusion_result.confidence,
                        "source": fusion_result.source,
                        "risk_level": fusion_result.risk_level,
                    },
                    latency_ms=(time.time() - t_d2_start) * 1000,
                    status="ok",
                ))

                record.fusion_has_obstacle = fusion_result.has_obstacle
                record.fusion_distance = fusion_result.distance
                record.fusion_angle = fusion_result.angle
                record.fusion_confidence = fusion_result.confidence
                record.fusion_source = fusion_result.source

                if fusion_result.source == "radar":
                    record.fusion_strategy = "radar_only"
                    record.fusion_weight_radar = 1.0
                    record.fusion_weight_vision = 0.0
                elif fusion_result.source == "vision":
                    record.fusion_strategy = "vision_only"
                    record.fusion_weight_radar = 0.0
                    record.fusion_weight_vision = 1.0
                elif fusion_result.source == "fusion":
                    record.fusion_strategy = "weighted_fusion"
                    record.fusion_weight_radar = fusion.radar_weight
                    record.fusion_weight_vision = fusion.vision_weight
                else:
                    record.fusion_strategy = "none"

                if fusion_result.has_obstacle:
                    extra = f" 融合检测: {fusion_result.distance:.1f}m [{fusion_result.risk_level}]"
                    report = report + extra if report else extra[1:]

            # ═══════════════════════════════════════════
            # D3: 超声波避障
            # ═══════════════════════════════════════════
            u_result = {"level": "safe", "distance": -1.0, "message": ""}
            if now - last_ultrasonic > 0.3:
                t_d3_start = time.time()
                u_result = ultrasonic.detect()
                last_ultrasonic = now

                record.ultrasonic_distance = u_result["distance"]
                record.ultrasonic_level = u_result["level"]
                record.ultrasonic_message = u_result["message"]
                record.sensors.append(SensorRecord(
                    sensor_name="D3_Ultrasonic",
                    raw_timestamp=t_d3_start,
                    raw_data={},
                    processed_result=u_result,
                    latency_ms=(time.time() - t_d3_start) * 1000,
                    status="ok",
                ))

                if u_result["level"] != "safe":
                    extra = f" 超声波: {u_result['message']}"
                    report = report + extra if report else extra[1:]

            # ═══════════════════════════════════════════
            # D4: IMU-光流融合
            # ═══════════════════════════════════════════
            imu_result = None
            if combined is not None:
                t_d4_start = time.time()
                gray = cv2.cvtColor(left_frame, cv2.COLOR_BGR2GRAY)
                mask = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)[1]
                imu_result = imu_flow.fuse(gray, mask)
                record.sensors.append(SensorRecord(
                    sensor_name="D4_IMUFlow",
                    raw_timestamp=t_d4_start,
                    raw_data={},
                    processed_result={
                        "motion_compensated": imu_result.motion_compensated,
                        "confidence": imu_result.confidence,
                        "imu_contribution": imu_result.imu_contribution,
                        "flow_contribution": imu_result.flow_contribution,
                    },
                    latency_ms=(time.time() - t_d4_start) * 1000,
                    status="ok",
                ))

                record.imu_motion_compensated = imu_result.motion_compensated
                record.imu_confidence = imu_result.confidence
                record.imu_contribution = imu_result.imu_contribution
                record.flow_contribution = imu_result.flow_contribution

                if imu_result.motion_compensated and imu_result.stabilized_mask is not None:
                    report = report + " [IMU运动补偿]" if report else "[IMU运动补偿]"

            # ═══════════════════════════════════════════
            # 最终决策：四级融合仲裁
            # ═══════════════════════════════════════════
            make_fusion_decision(record, stereo_obs, fusion_result, u_result, imu_result, logger)

            # 记录决策
            record.report_text = report
            record.action_taken = "tts_speak" if report else "none"

            # 输出日志
            logger.log_frame(record)

            # 语音播报
            if report and (now - last_report) > STEREO_CONFIG["speak_interval"]:
                tts_speak(report)
                last_report = now

            # 可视化
            if STEREO_CONFIG["show"] and combined is not None:
                left_view = combined[:, :combined.shape[1]//2].copy()
                if fusion_result is not None:
                    left_view = fusion.draw_overlay(left_view, fusion_result)
                cv2.imshow("Navigation View", left_view)
                if depth_3d is not None:
                    cv2.imshow("Depth Map", depth_3d)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("[FULL_NAV] 用户退出")
                break

    except KeyboardInterrupt:
        print("[FULL_NAV] 用户中断")
    finally:
        detector.stop()
        ultrasonic.stop()
        logger.print_report()
        logger.export_json()
        print("[FULL_NAV] 已停止")


def run_nav_master():
    """状态机导航模式 - NavigationMaster + IMU光流融合"""
    import cv2
    import time
    from src.navigation import NavigationMaster, BlindPathNavigator, CrossStreetNavigator
    from src.navigation import get_imu_flow_fusion
    from src.config.detector_config import MODEL_PATH
    from src.utils.tts_engine import tts_speak
    from src.detector import USBStereoCamera

    cam = USBStereoCamera(cam_id=0, use_rectify=True)
    blind_nav = BlindPathNavigator(model_path=MODEL_PATH)
    cross_nav = CrossStreetNavigator(model_path=MODEL_PATH)
    imu_flow = get_imu_flow_fusion()

    nav = NavigationMaster(blind_nav=blind_nav, cross_nav=cross_nav)
    nav.start_blind_path_navigation()

    print("[NAV_MASTER] 状态机导航启动（NavigationMaster + IMU光流融合）")
    print("[NAV_MASTER] 状态: IDLE→BLINDPATH→CROSSING→...")
    print("[NAV_MASTER] 按 Q 退出")

    try:
        while True:
            _, _, left_rect, _, _, _ = cam.read()
            if left_rect is None:
                time.sleep(0.1)
                continue

            gray = cv2.cvtColor(left_rect, cv2.COLOR_BGR2GRAY)
            result = nav.process_frame(left_rect)

            imu_result = imu_flow.fuse(gray,
                cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)[1])

            if result.guidance_text:
                current = time.time()
                if current - nav.last_guidance_ts > nav.min_tts_interval:
                    tts_speak(result.guidance_text)
                    nav.last_guidance_ts = current

            if result.annotated_image is not None:
                annotated = result.annotated_image.copy()
                cv2.putText(annotated, f"State: {result.state}", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                if imu_result.motion_compensated:
                    cv2.putText(annotated, "IMU Compensated", (10, 60),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                cv2.imshow("Navigation Master", annotated)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("[NAV_MASTER] 用户退出")
                break

    except KeyboardInterrupt:
        print("[NAV_MASTER] 用户中断")
    finally:
        cam.release()
        cv2.destroyAllWindows()
        print("[NAV_MASTER] 已停止")

def run_voice_navigation():
    """语音导航模式 - ASR语音输入 → RoutePlanner → TTS反馈"""
    from src.navigation import get_voice_navigator, VoiceNavigator
    from src.utils.tts_engine import tts_speak

    amap_key = os.getenv("AMAP_API_KEY", "")
    if not amap_key:
        print("[VOICE_PLAN] 提示: 未设置 AMAP_API_KEY 环境变量，路线规划不可用")
        print("[VOICE_PLAN] 请复制 .env.example 为 .env 并填入高德地图API密钥")

    nav = get_voice_navigator(amap_key)
    print("[VOICE_PLAN] 语音导航模式启动")
    print("[VOICE_PLAN] 使用方法: 说出'导航到北京西站'/'搜索附近餐厅'等")
    print("[VOICE_PLAN] 输入 'quit' 或 Ctrl+C 退出")

    if not amap_key:
        print("[VOICE_PLAN] 进入演示模式（使用模拟数据）")
        _run_voice_demo(nav)
    else:
        tts_speak("语音导航已就绪，请说出目的地")
        nav.start_listening()
        try:
            while True:
                cmd = input("🎤 请输入指令: ").strip()
                if cmd.lower() in ('quit', 'exit', 'q'):
                    break
                if not cmd:
                    continue
                result = nav.process_command(cmd)
                print(f"  → {result['response']}")
                tts_speak(result['response'])
                if result.get('action') == 'navigate':
                    step = nav.get_next_step()
                    if step:
                        tts_speak(f"第一步: {step}")
        except KeyboardInterrupt:
            print()
        finally:
            nav.cleanup()

def _run_voice_demo(nav):
    from src.utils.tts_engine import tts_speak
    tts_speak("语音导航演示模式已启动")
    while True:
        try:
            cmd = input("🎤 请输入指令 (quit退出): ").strip()
            if cmd.lower() in ('quit', 'exit', 'q'):
                break
            if not cmd:
                continue
            if "导航到" in cmd or "去" in cmd:
                dest = cmd.split("导航到")[-1].strip() if "导航到" in cmd else cmd.split("去")[-1].strip()
                response = f"演示: 已规划到{dest}的路线，全程约5.2公里，预计需要15分钟"
            elif "搜索" in cmd:
                kw = cmd.split("搜索")[-1].strip()
                response = f"演示: 找到3个{kw}相关结果：{kw}1号、{kw}2号、{kw}3号"
            else:
                response = f"演示: 已收到指令'{cmd}'"
            print(f"  → {response}")
            tts_speak(response)
        except KeyboardInterrupt:
            print()
            break

def run_navigation_web():
    """Web导航服务"""
    from src.navigation.web_navigation import WebNavigationService
    amap_key = os.getenv("AMAP_API_KEY", "")
    if not amap_key:
        print("[NAVIGATION] 警告: 未设置 AMAP_API_KEY，使用内置Key（可能受限）")
        amap_key = "d04a9a4c0e4417163fb87e87816c936e"
    nav_service = WebNavigationService(api_key=amap_key, host="0.0.0.0", port=5000)
    nav_service.run()

def run_websocket_server():
    """WebSocket服务器模式"""
    import uvicorn
    import app_main
    print("[WEBSOCKET] 启动WebSocket服务...")
    uvicorn.run("app_main:app", host="0.0.0.0", port=8000, reload=False)

def main():
    parser = argparse.ArgumentParser(
        description="AI Glasses 导盲设备 - 双目深度版",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python main.py                          默认双目深度检测
  python main.py --mode full_nav          完整导航（多模态融合）
  python main.py --mode voice_plan        语音指令 → 路线规划
  python main.py --mode nav_master        状态机导航
  python main.py --mode navigation        启动Web导航服务
  python main.py --mode detection          单目检测
"""
    )
    parser.add_argument("--mode", type=str, default="stereo",
        choices=["stereo", "detection", "full_nav", "nav_master", "voice_plan",
                 "navigation", "websocket"],
        help="运行模式")
    parser.add_argument("--source", type=int, default=0, help="摄像头索引")
    parser.add_argument("--show", action="store_true", help="显示检测窗口")
    parser.add_argument("--cam_id", type=int, default=0, help="双目摄像头ID")

    args = parser.parse_args()

    from src.config.detector_config import STEREO_CONFIG, INFERENCE_CONFIG
    STEREO_CONFIG["cam_id"] = args.cam_id
    INFERENCE_CONFIG["source"] = args.source
    if args.show:
        STEREO_CONFIG["show"] = True
        INFERENCE_CONFIG["show"] = True

    mode_handlers = {
        "stereo": run_stereo_depth,
        "detection": run_detection,
        "full_nav": run_full_navigation,
        "nav_master": run_nav_master,
        "voice_plan": run_voice_navigation,
        "navigation": run_navigation_web,
        "websocket": run_websocket_server,
    }

    handler = mode_handlers.get(args.mode)
    if handler:
        handler()
    else:
        print(f"未知模式: {args.mode}")
        sys.exit(1)

if __name__ == "__main__":
    main()
