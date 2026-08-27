from ultralytics import YOLO
import cv2
import numpy as np
import time
import win32com.client
import threading
from threading import Lock


# --------------------------
# 1. 单USB双目相机类（新增深度图生成功能）
# --------------------------
class USBStreoCamera:
    def __init__(self, cam_id=0):
        """初始化单USB双目相机（含深度图生成）"""
        # 打开相机（添加CAP_DSHOW解决Windows调用问题）
        self.cam = cv2.VideoCapture(cam_id, cv2.CAP_DSHOW)

        # 自动适配双目分辨率（优先左右合并模式，宽高比接近2:1）
        self.set_best_resolution()
        # 初始化StereoSGBM深度估计算法（用于生成深度图）
        self.stereo = cv2.StereoSGBM_create(
            minDisparity=0,          # 最小视差值
            numDisparities=128,      # 视差范围（必须是16的倍数）
            blockSize=5,             # 匹配窗口大小
            P1=8 * 3 * 5 ** 2,       # 平滑项参数1
            P2=32 * 3 * 5 ** 2,      # 平滑项参数2（需大于P1）
            disp12MaxDiff=1,         # 左右一致性检查阈值
            uniquenessRatio=10,      # 过滤模糊匹配
            speckleWindowSize=100,   # 噪声去除窗口
            speckleRange=32          # 噪声去除范围
        )
        self.depth_colormap = cv2.COLORMAP_JET  # 深度图颜色映射（红色近、蓝色远）
        print("USB双目相机（含深度图功能）初始化成功")

    def set_best_resolution(self):
        """自动选择相机支持的双目分辨率"""
        candidate_res = [(1280,480)]       #(3840,1080)、(2160,1080)、(3040,1520)、(3840,1520)、(2560,720)、(1280,480)
        for w, h in candidate_res:
            self.cam.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            self.cam.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
            actual_w = int(self.cam.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_h = int(self.cam.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if actual_w == w and actual_h == h:
                self.actual_w, self.actual_h = actual_w, actual_h
                print(f"双目分辨率：{actual_w}x{actual_h}，分割后左右目：{actual_w // 2}x{actual_h}")
                return
        # 若未匹配，使用相机默认分辨率
        self.actual_w = int(self.cam.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.actual_h = int(self.cam.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"使用默认分辨率：{self.actual_w}x{self.actual_h}")

    def get_stereo_frames_and_depth(self):
        """获取分割后的左右目画面 + 彩色深度图（深度图仅可视化）"""
        ret, frame = self.cam.read()
        if not ret:
            return None, None, None  # 左目、右目、深度图
        # 1. 分割左右目画面
        left_frame = frame[:, :self.actual_w // 2]
        right_frame = frame[:, self.actual_w // 2:]
        # 2. 转为灰度图（深度计算需单通道）
        left_gray = cv2.cvtColor(left_frame, cv2.COLOR_BGR2GRAY)
        right_gray = cv2.cvtColor(right_frame, cv2.COLOR_BGR2GRAY)
        # 3. 计算视差图并转换为彩色深度图
        disparity = self.stereo.compute(left_gray, right_gray).astype(np.float32) / 16.0
        # 视差图归一化（映射到0-255范围，便于可视化）
        disparity_normalized = cv2.normalize(disparity, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        depth_colored = cv2.applyColorMap(disparity_normalized, self.depth_colormap)
        return left_frame, right_frame, depth_colored

    def release(self):
        """释放相机资源"""
        self.cam.release()
        print("双目相机资源已释放")


# --------------------------
# 2. 颜色识别工具类（不变）
# --------------------------
class ColorDetector:
    def __init__(self):
        self.color_ranges = {
            "红色": [(0, 80, 50), (10, 255, 255), (170, 80, 50), (180, 255, 255)],
            "橙色": [(11, 80, 50), (25, 255, 255)],
            "黄色": [(26, 80, 50), (34, 255, 255)],
            "绿色": [(35, 80, 50), (77, 255, 255)],
            "蓝色": [(100, 80, 50), (124, 255, 255)],
            "紫色": [(125, 80, 50), (150, 255, 255)],
            "黑色": [(0, 0, 0), (180, 255, 60)],
            "白色": [(0, 0, 180), (180, 50, 255)]
        }

    def get_dominant_color(self, roi):
        if roi is None or roi.size == 0:
            return "未知颜色"
        # 预处理：模糊+统一尺寸
        roi_blur = cv2.GaussianBlur(roi, (5, 5), 0)
        hsv_roi = cv2.cvtColor(roi_blur, cv2.COLOR_BGR2HSV)
        hsv_roi = cv2.resize(hsv_roi, (50, 50))
        total_pix = hsv_roi.shape[0] * hsv_roi.shape[1]

        max_count = 0
        dom_color = "未知颜色"
        # 匹配颜色范围
        for color, ranges in self.color_ranges.items():
            if color == "红色":
                mask1 = cv2.inRange(hsv_roi, np.array(ranges[0]), np.array(ranges[1]))
                mask2 = cv2.inRange(hsv_roi, np.array(ranges[2]), np.array(ranges[3]))
                mask = cv2.bitwise_or(mask1, mask2)
            else:
                mask = cv2.inRange(hsv_roi, np.array(ranges[0]), np.array(ranges[1]))

            color_pix = cv2.countNonZero(mask)
            if color_pix / total_pix > 0.2 and color_pix > max_count:
                max_count = color_pix
                dom_color = color

        # 亮度兜底判断
        if dom_color == "未知颜色":
            avg_bright = np.mean(hsv_roi[:, :, 2])
            dom_color = "浅色" if avg_bright > 200 else "深色"
        return dom_color


# --------------------------
# 3. 语音播报工具（异步无阻塞，不变）
# --------------------------
def init_voice():
    """初始化语音引擎"""
    try:
        speaker = win32com.client.Dispatch("SAPI.SpVoice")
        # 选择第一个可用语音（可根据需求切换索引）
        speaker.Voice = speaker.GetVoices()[0]
        speaker.Speak("双目导盲设备已启动，开始检测前方目标")
        return speaker
    except Exception as e:
        print(f"语音初始化失败：{e}")
        return None


# 全局语音实例与锁（避免多线程冲突）
global_speaker = init_voice()
speak_lock = Lock()


def speak_async(text):
    """异步播报，不阻塞主循环"""
    if not global_speaker:
        print(f"语音未初始化，播报文本：{text}")
        return

    def _speak():
        with speak_lock:
            try:
                global_speaker.Speak(text)
            except Exception as e:
                print(f"播报错误：{e}")

    threading.Thread(target=_speak, daemon=True).start()


# --------------------------
# 4. 亮度调节与水坑检测（不变）
# --------------------------
def adjust_brightness(frame):
    """昏暗环境自动调亮（基于灰度平均亮度）"""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    avg_gray = np.mean(gray)
    if avg_gray < 50:  # 亮度低于50视为昏暗
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        v_adjusted = np.clip(v + 80, 0, 255)  # 提高亮度，避免过曝
        hsv_adjusted = cv2.merge((h, s, v_adjusted))
        return cv2.cvtColor(hsv_adjusted, cv2.COLOR_HSV2BGR)
    return frame


def detect_and_mark_puddles(frame, yolo_results):
    """水坑检测（仅地面区域+防玻璃误识别）"""
    frame_h, frame_w = frame.shape[:2]
    puddle_count = 0
    puddle_boxes = []
    # 仅检测画面底部30%（地面区域）
    ground_y_start = int(frame_h * 0.7)
    ground_roi = frame[ground_y_start:, :]
    if ground_roi.size == 0:
        return frame, puddle_count, puddle_boxes

    # 高反光+蓝色调过滤（水坑反射特征）
    hsv_ground = cv2.cvtColor(ground_roi, cv2.COLOR_BGR2HSV)
    # 亮度掩码（V通道>200）
    _, bright_mask = cv2.threshold(hsv_ground[:, :, 2], 200, 255, cv2.THRESH_BINARY)
    bright_mask = cv2.GaussianBlur(bright_mask, (5, 5), 0)
    # 蓝色调掩码
    lower_blue = np.array([90, 50, 0])
    upper_blue = np.array([130, 255, 255])
    blue_mask = cv2.inRange(hsv_ground, lower_blue, upper_blue)
    # 合并掩码
    puddle_mask = cv2.bitwise_and(bright_mask, blue_mask)

    # 过滤YOLO检测的玻璃类目标（避免误判）
    glass_classes = {"window", "mirror", "glass", "door"}
    glass_boxes = []
    for box in yolo_results.boxes:
        cls_name = yolo_results.names[int(box.cls)]
        if cls_name in glass_classes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            glass_boxes.append((x1, y1, x2, y2))

    # 轮廓检测与过滤
    contours, _ = cv2.findContours(puddle_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 800:  # 过滤小反光点
            continue
        # 过滤规则矩形（玻璃多为规则形状）
        x, y, w, h = cv2.boundingRect(cnt)
        rect_area = w * h
        rectangularity = area / rect_area if rect_area > 0 else 0
        if rectangularity > 0.85:
            continue
        # 过滤与玻璃重叠区域
        puddle_center_x = x + w // 2
        puddle_center_y = ground_y_start + y + h // 2
        is_glass_overlap = any(gx1 < puddle_center_x < gx2 and gy1 < puddle_center_y < gy2
                               for gx1, gy1, gx2, gy2 in glass_boxes)
        if is_glass_overlap:
            continue

        # 标记水坑（青色框+文字）
        puddle_count += 1
        global_x1, global_y1 = x, ground_y_start + y
        global_x2, global_y2 = x + w, ground_y_start + y + h
        puddle_boxes.append((global_x1, global_y1, global_x2, global_y2))
        # 绘制框选
        cv2.rectangle(frame, (global_x1, global_y1), (global_x2, global_y2), (255, 255, 0), 3)
        # 绘制文字背景与文字
        text = "水坑"
        text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
        text_x = global_x1 + 10
        text_y = global_y1 - 10 if global_y1 - 10 > 0 else global_y1 + 30
        cv2.rectangle(frame, (text_x - 5, text_y - text_size[1] - 5),
                      (text_x + text_size[0] + 5, text_y + 5), (255, 255, 0), -1)
        cv2.putText(frame, text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return frame, puddle_count, puddle_boxes


# --------------------------
# 5. YOLO目标检测配置与主逻辑（不变）
# --------------------------
# YOLO类别映射（中文+量词）
CLASS_CONFIG = {
    "person": ("人", "个"),
    "bicycle": ("自行车", "辆"),
    "car": ("汽车", "辆"),
    "motorcycle": ("摩托车", "辆"),
    "airplane": ("飞机", "架"),
    "bus": ("公交车", "辆"),
    "train": ("火车", "列"),
    "truck": ("卡车", "辆"),
    "boat": ("船", "艘"),
    "traffic light": ("交通信号灯", "个"),
    "fire hydrant": ("消防栓", "个"),
    "stop sign": ("停止标志", "个"),
    "parking meter": ("停车计时器", "个"),
    "bench": ("长椅", "张"),
    "bird": ("鸟", "只"),
    "cat": ("猫", "只"),
    "dog": ("狗", "只"),
    "horse": ("马", "匹"),
    "sheep": ("绵羊", "只"),
    "cow": ("牛", "头"),
    "elephant": ("大象", "头"),
    "bear": ("熊", "头"),
    "zebra": ("斑马", "只"),
    "giraffe": ("长颈鹿", "只"),
    "backpack": ("背包", "个"),
    "umbrella": ("雨伞", "把"),
    "handbag": ("手提包", "个"),
    "tie": ("领带", "条"),
    "suitcase": ("行李箱", "个"),
    "frisbee": ("飞盘", "个"),
    "skis": ("滑雪板", "副"),
    "snowboard": ("滑雪板", "块"),
    "sports ball": ("运动球", "个"),
    "kite": ("风筝", "个"),
    "baseball bat": ("棒球棒", "根"),
    "baseball glove": ("棒球手套", "只"),
    "skateboard": ("滑板", "个"),
    "surfboard": ("冲浪板", "块"),
    "tennis racket": ("网球拍", "个"),
    "bottle": ("瓶子", "个"),
    "wine glass": ("酒杯", "个"),
    "cup": ("杯子", "个"),
    "fork": ("叉子", "把"),
    "knife": ("刀", "把"),
    "spoon": ("勺子", "把"),
    "bowl": ("碗", "个"),
    "banana": ("香蕉", "根"),
    "apple": ("苹果", "个"),
    "sandwich": ("三明治", "个"),
    "orange": ("橙子", "个"),
    "broccoli": ("西兰花", "个"),
    "carrot": ("胡萝卜", "根"),
    "hot dog": ("热狗", "个"),
    "pizza": ("披萨", "个"),
    "donut": ("甜甜圈", "个"),
    "cake": ("蛋糕", "个"),
    "chair": ("椅子", "把"),
    "couch": ("沙发", "个"),
    "potted plant": ("盆栽植物", "盆"),
    "bed": ("床", "张"),
    "dining table": ("餐桌", "张"),
    "toilet": ("马桶", "个"),
    "tv": ("电视机", "台"),
    "laptop": ("笔记本电脑", "台"),
    "mouse": ("鼠标", "个"),
    "remote": ("遥控器", "个"),
    "keyboard": ("键盘", "个"),
    "cell phone": ("手机", "台"),
    "microwave": ("微波炉", "台"),
    "oven": ("烤箱", "台"),
    "toaster": ("烤面包机", "台"),
    "sink": ("水槽", "个"),
    "refrigerator": ("冰箱", "台"),
    "book": ("书", "本"),
    "clock": ("时钟", "个"),
    "vase": ("花瓶", "个"),
    "scissors": ("剪刀", "把"),
    "teddy bear": ("泰迪熊", "个"),
    "hair drier": ("吹风机", "个"),
    "toothbrush": ("牙刷", "把")
}

# YOLO模型初始化（替换为你的模型路径）
MODEL_PATH = "E:/AIglasses/rod_yolo26s_aug/weights/best.pt"
try:
    model = YOLO(MODEL_PATH)
    print(f"YOLO模型加载成功：{MODEL_PATH}")
except Exception as e:
    print(f"YOLO模型加载失败：{e}")
    exit()

# 核心参数
DETECTION_CONF = 0.3  # 目标检测置信度阈值
SPEAK_INTERVAL = 1.5  # 播报间隔（避免重复）
last_speak_time = 0  # 上次播报时间戳
color_detector = ColorDetector()  # 颜色识别实例


# --------------------------
# 6. 主循环（新增深度图视窗显示）
# --------------------------
def main():
    global last_speak_time
    # 初始化双目相机（确认cam号，含深度图功能）
    try:
        stereo_cam = USBStreoCamera(cam_id=0)
    except Exception as e:
        print(f"相机初始化失败：{e}")
        return

    try:
        while True:
            current_time = time.time()
            # 1. 获取双目画面 + 彩色深度图（深度图仅可视化）
            left_frame, right_frame, depth_colored = stereo_cam.get_stereo_frames_and_depth()
            if left_frame is None or right_frame is None or depth_colored is None:
                print("无法获取双目画面或深度图，重试...")
                time.sleep(0.1)
                continue

            # 2. 左右目画面同时预处理（调亮）
            left_bright = adjust_brightness(left_frame)
            right_bright = adjust_brightness(right_frame)

            # 3. 左右目同时执行YOLO检测
            # 左目检测
            yolo_left = model.predict(
                source=left_bright,
                conf=DETECTION_CONF,
                imgsz=480,
                device=0 if cv2.cuda.getCudaEnabledDeviceCount() > 0 else -1,
                verbose=False
            )[0]
            # 右目检测
            yolo_right = model.predict(
                source=right_bright,
                conf=DETECTION_CONF,
                imgsz=480,
                device=0 if cv2.cuda.getCudaEnabledDeviceCount() > 0 else -1,
                verbose=False
            )[0]

            # 4. 左右目同时绘制检测框
            left_with_detections = yolo_left.plot(conf=False, labels=True, line_width=2)
            right_with_detections = yolo_right.plot(conf=False, labels=True, line_width=2)

            # 5. 左右目同时执行水坑检测
            left_final, puddle_left, _ = detect_and_mark_puddles(left_with_detections, yolo_left)
            right_final, puddle_right, _ = detect_and_mark_puddles(right_with_detections, yolo_right)
            total_puddle = puddle_left + puddle_right

            # 6. 目标统计与颜色识别（合并左右目，避免重复播报）
            current_obstacles = []
            # 左目目标统计
            for box in yolo_left.boxes:
                cls_name = yolo_left.names[int(box.cls)]
                if cls_name not in CLASS_CONFIG:
                    continue
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(left_bright.shape[1], x2), min(left_bright.shape[0], y2)
                target_roi = left_bright[y1:y2, x1:x2]
                target_color = color_detector.get_dominant_color(target_roi) if cls_name != "person" else "未知颜色"
                current_obstacles.append((cls_name, target_color))
            # 右目目标统计（去重）
            for box in yolo_right.boxes:
                cls_name = yolo_right.names[int(box.cls)]
                if cls_name not in CLASS_CONFIG:
                    continue
                if not any(cls == cls_name for cls, _ in current_obstacles):
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(right_bright.shape[1], x2), min(right_bright.shape[0], y2)
                    target_roi = right_bright[y1:y2, x1:x2]
                    target_color = color_detector.get_dominant_color(target_roi) if cls_name != "person" else "未知颜色"
                    current_obstacles.append((cls_name, target_color))

            # 7. 生成播报内容
            speak_content = []
            obstacle_stats = {}
            for cls, color in current_obstacles:
                obstacle_stats[(cls, color)] = obstacle_stats.get((cls, color), 0) + 1
            for (cls, color), count in obstacle_stats.items():
                chinese_cls, unit = CLASS_CONFIG[cls]
                if cls == "person":
                    speak_content.append(f"{chinese_cls}{count}{unit}")
                else:
                    speak_content.append(f"{color}{chinese_cls}{count}{unit}")
            if total_puddle > 0:
                speak_content.append(f"{total_puddle}个水坑")

            # 8. 执行播报
            if speak_content and (current_time - last_speak_time) > SPEAK_INTERVAL:
                full_text = f"前方检测到：{', '.join(speak_content)}，请注意避让"
                speak_async(full_text)
                last_speak_time = current_time

            # 9. 多视窗显示（新增深度图视窗）
            # 9.1 拼接左右目检测画面
            if left_final.shape[0] != right_final.shape[0]:
                right_final = cv2.resize(right_final, (right_final.shape[1], left_final.shape[0]))
            cv2.putText(left_final, "Left Camera (Detection)", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(right_final, "Right Camera (Detection)", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            combined_detection = np.hstack((left_final, right_final))

            # 9.2 深度图视窗（添加标题，仅可视化）
            cv2.putText(depth_colored, "Depth Map (Visual Only)", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)  # 白色文字（与深度图对比明显）

            # 9.3 显示三个视窗
            cv2.imshow("1. Left + Right Detection", combined_detection)  # 左右目检测画面
            cv2.imshow("2. Depth Map", depth_colored)                   # 新增深度图视窗

            # 按Q退出
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("用户触发退出")
                break

    except Exception as e:
        print(f"主循环错误：{e}")
    finally:
        # 释放所有资源
        stereo_cam.release()
        cv2.destroyAllWindows()
        print("所有资源已释放，设备停止运行")


if __name__ == "__main__":
    main()