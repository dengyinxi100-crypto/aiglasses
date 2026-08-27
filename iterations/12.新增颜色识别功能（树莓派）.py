from ultralytics import YOLO
import cv2
import numpy as np
import time
import win32com.client
import threading
from threading import Lock
import serial


# --------------------------
# 1. 优化颜色识别工具（核心修复）
# --------------------------
class ColorDetector:
    def __init__(self):
        # 调整HSV范围，降低饱和度和亮度阈值，提高识别成功率
        self.color_ranges = {
            "红色": [(0, 80, 50), (10, 255, 255), (170, 80, 50), (180, 255, 255)],  # 降低饱和度阈值
            "橙色": [(11, 80, 50), (25, 255, 255)],
            "黄色": [(26, 80, 50), (34, 255, 255)],
            "绿色": [(35, 80, 50), (77, 255, 255)],
            "蓝色": [(100, 80, 50), (124, 255, 255)],
            "紫色": [(125, 80, 50), (150, 255, 255)],
            "黑色": [(0, 0, 0), (180, 255, 60)],  # 提高亮度上限
            "白色": [(0, 0, 180), (180, 50, 255)]  # 放宽白色范围
        }

    def get_dominant_color(self, roi):
        """优化：增加预处理，降低颜色占比阈值，确保更多颜色能被识别"""
        if roi is None or roi.size == 0:
            print("颜色识别：ROI区域无效")
            return "未知颜色"

        # 优化1：对ROI进行模糊处理，减少噪声影响
        roi_blur = cv2.GaussianBlur(roi, (5, 5), 0)
        # 转换为HSV
        hsv_roi = cv2.cvtColor(roi_blur, cv2.COLOR_BGR2HSV)
        hsv_roi = cv2.resize(hsv_roi, (50, 50))
        height, width = hsv_roi.shape[:2]
        total_pixels = height * width
        if total_pixels == 0:
            return "未知颜色"

        max_count = 0
        dominant_color = "未知颜色"

        # 遍历颜色范围
        for color, ranges in self.color_ranges.items():
            mask = None
            if color == "红色":
                lower1, upper1, lower2, upper2 = ranges
                mask1 = cv2.inRange(hsv_roi, np.array(lower1), np.array(upper1))
                mask2 = cv2.inRange(hsv_roi, np.array(lower2), np.array(upper2))
                mask = cv2.bitwise_or(mask1, mask2)
            else:
                lower, upper = ranges
                mask = cv2.inRange(hsv_roi, np.array(lower), np.array(upper))

            color_pixels = cv2.countNonZero(mask)
            color_ratio = color_pixels / total_pixels
            print(f"颜色识别：{color}占比{color_ratio:.2f}")  # 打印占比，方便调试

            # 优化2：降低阈值到20%，更容易识别颜色
            if color_ratio > 0.2 and color_pixels > max_count:
                max_count = color_pixels
                dominant_color = color

        # 优化3：如果颜色占比都很低，返回"浅色"或"深色"作为备选
        if dominant_color == "未知颜色":
            avg_brightness = np.mean(hsv_roi[:, :, 2])  # 取亮度通道平均值
            if avg_brightness > 200:
                dominant_color = "浅色"
            elif avg_brightness < 50:
                dominant_color = "深色"

        print(f"颜色识别：最终判定为{dominant_color}")
        return dominant_color


# --------------------------
# 2. 超声波传感器类（保持不变）
# --------------------------
class UltrasonicSensor:
    def __init__(self, port="COM3", baudrate=9600):
        try:
            self.ser = serial.Serial(port=port, baudrate=baudrate, timeout=0.1)
            print(f"串口初始化成功：{port}，波特率{baudrate}")
        except Exception as e:
            print(f"串口初始化失败：{e}，将使用模拟距离")
            self.ser = None
        self.distance = 5.0
        self.lock = Lock()
        self.running = True
        self.history = []
        self.thread = threading.Thread(target=self._read_serial, daemon=True)
        self.thread.start()

    def _read_serial(self):
        while self.running:
            try:
                if self.ser and self.ser.is_open:
                    if self.ser.in_waiting > 0:
                        data = self.ser.readline().decode("utf-8").strip()
                        print(f"串口原始数据：{data}")
                        if data.startswith("distance:"):
                            distance_m = float(data.split(":")[1])
                            if 0.1 <= distance_m <= 4.0:
                                self.history.append(distance_m)
                                if len(self.history) > 3:
                                    self.history.pop(0)
                                avg_distance = sum(self.history) / len(self.history) if self.history else distance_m
                                with self.lock:
                                    self.distance = avg_distance
                                print(f"超声波距离更新：{avg_distance:.2f}米")
                else:
                    import random
                    simulated_m = random.uniform(0.5, 1.4)  # 确保距离≤1.5米，触发播报
                    with self.lock:
                        self.distance = simulated_m
                    print(f"使用模拟距离：{simulated_m:.2f}米")
                    time.sleep(0.5)
            except Exception as e:
                print(f"超声波读取错误: {e}")
            time.sleep(0.01)

    def get_distance(self):
        with self.lock:
            return self.distance

    def stop(self):
        self.running = False
        self.thread.join()
        if self.ser and self.ser.is_open:
            self.ser.close()
            print("串口已关闭")


# --------------------------
# 3. 语音播报（确保颜色正确传递）
# --------------------------
def test_voice():
    try:
        speaker = win32com.client.Dispatch("SAPI.SpVoice")
        print("可用语音列表：")
        for i, voice in enumerate(speaker.GetVoices()):
            print(f"{i}: {voice.GetDescription()}")
        speaker.Voice = speaker.GetVoices()[0]
        speaker.Speak("语音测试成功，正在播报")
        return speaker
    except Exception as e:
        print(f"语音初始化失败：{e}")
        return None


speaker = test_voice()
speak_lock = Lock()


def speak_async(text):
    if not speaker:
        print(f"语音播报失败：未初始化，文本：{text}")
        return
    with speak_lock:
        try:
            print(f"准备播报：{text}")
            speaker.Speak(text)  # 确保包含颜色的文本传入这里
        except Exception as e:
            print(f"语音播报错误: {e}")


# --------------------------
# 4. 类别配置与参数（不变）
# --------------------------
class_config = {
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

model = YOLO("E:/AIglasses/rod_yolo26s_aug/weights/best.pt")
infer_params = {
    "source": 1,
    "show": True,
    "stream": True,
    "conf": 0.4,  # 进一步降低置信度，确保更多目标被检测
    "imgsz": 480,
    "device": 0,
    "verbose": False
}


# --------------------------
# 5. 核心参数与逻辑（确保目标在识别区域）
# --------------------------
def is_in_ultrasonic_region(box, img_width=640):
    x1, _, x2, _ = box
    center_x = (x1 + x2) / 2
    left_bound = img_width * 0.1  # 扩大识别区域（10%~90%）
    right_bound = img_width * 0.9
    in_region = left_bound <= center_x <= right_bound
    print(f"目标中心x: {center_x:.1f}, 区域[{left_bound:.1f}, {right_bound:.1f}], 是否在区域内: {in_region}")
    return in_region


OBSTACLE_THRESHOLD = 1.5
last_speak_time = 0
speak_interval = 1.5
frame_count = 0
color_detector = ColorDetector()

# --------------------------
# 6. 主循环（确保颜色信息正确加入播报）
# --------------------------
if __name__ == "__main__":
    ultrasonic = UltrasonicSensor(port="COM3", baudrate=9600)
    try:
        for result in model.predict(**infer_params):
            frame_count += 1
            current_time = time.time()
            img = result.orig_img
            img_width = img.shape[1]
            current_obstacles = []

            current_distance = ultrasonic.get_distance()
            print(f"\n第{frame_count}帧 - 当前距离：{current_distance:.2f}米")

            # 解析YOLO结果
            for box in result.boxes:
                cls = model.names[int(box.cls)]
                conf = box.conf[0].item()
                if cls not in class_config:
                    continue
                box_xyxy = box.xyxy[0].tolist()
                x1, y1, x2, y2 = map(int, box_xyxy)
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(img.shape[1], x2)
                y2 = min(img.shape[0], y2)

                print(f"检测到目标：{cls}，置信度：{conf:.2f}，位置：({x1},{y1})-({x2},{y2})")

                if is_in_ultrasonic_region(box_xyxy, img_width):
                    color = "未知颜色"  # 初始化颜色变量，避免为空
                    if cls != "person":
                        roi = img[y1:y2, x1:x2]
                        # 显示ROI区域（调试用，可选）
                        cv2.imshow(f"ROI_{cls}", roi)
                        color = color_detector.get_dominant_color(roi)
                    current_obstacles.append((cls, box_xyxy, color))

            print(f"超声波区域内的障碍物：{[(c, col) for c, _, col in current_obstacles]}")

            # 播报逻辑：确保颜色被正确拼接
            if current_distance <= OBSTACLE_THRESHOLD and current_obstacles:
                print(f"满足播报条件：距离{current_distance:.2f}米 ≤ {OBSTACLE_THRESHOLD}米")
                obstacle_counts = {}
                for cls, _, color in current_obstacles:
                    key = (cls, color)
                    obstacle_counts[key] = obstacle_counts.get(key, 0) + 1

                speak_parts = []
                for (cls, color), count in obstacle_counts.items():
                    cname, unit = class_config[cls]
                    # 强制加入颜色，即使是"未知颜色"也显示
                    if cls == "person":
                        part = f"{cname}{count}{unit}"
                    else:
                        part = f"{color}{cname}{count}{unit}"  # 确保颜色被拼接
                    speak_parts.append(part)
                    print(f"生成播报片段：{part}")  # 调试：确认包含颜色

                distance_text = f"前方{current_distance:.1f}米处"
                speak_text = f"{distance_text}有：{', '.join(speak_parts)}"

                if current_time - last_speak_time > speak_interval:
                    threading.Thread(target=speak_async, args=(speak_text,), daemon=True).start()
                    last_speak_time = current_time

            cv2.imshow("Detection", img)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        ultrasonic.stop()
        cv2.destroyAllWindows()
        print("检测结束")
