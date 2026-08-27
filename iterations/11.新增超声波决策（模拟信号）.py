from ultralytics import YOLO
import cv2
import time
import win32com.client
import threading
from threading import Lock
# 注释掉树莓派专属库（Windows不支持）
# import RPi.GPIO as GPIO  # 树莓派GPIO库（Windows调试时注释）


# --------------------------
# 1. 模拟超声波传感器类（核心修改：替代真实硬件）
# --------------------------
class UltrasonicSensor:
    def __init__(self, trig_pin=23, echo_pin=24):  # 保留参数名，保持接口一致
        self.distance = 5.0  # 初始距离（默认5米外）
        self.lock = Lock()  # 线程安全锁
        self.running = True
        # 滑动平均历史记录（模拟真实场景的噪声处理）
        self.history = []
        # 启动模拟线程（生成随机距离数据）
        self.thread = threading.Thread(target=self._simulate_distance, daemon=True)
        self.thread.start()

    def _simulate_distance(self):
        """模拟超声波数据：随机生成0.1~4米的距离，带轻微波动"""
        import random
        while self.running:
            try:
                # 模拟距离（可根据测试需求调整范围）
                # 例：大部分时间在1~3米，偶尔出现近距离障碍物
                base_distance = random.uniform(1.0, 3.0)
                # 加入随机波动（±0.3米）
                fluctuation = random.uniform(-0.3, 0.3)  # 4空格缩进 + 英文变量
                simulated_m = base_distance + fluctuation  # 补充计算逻辑
                # 确保在有效范围内（0.1~4米）
                simulated_m = max(0.1, min(4.0, simulated_m))

                # 应用滑动平均（与真实逻辑一致）
                self.history.append(simulated_m)
                if len(self.history) > 3:
                    self.history.pop(0)
                avg_distance = sum(self.history) / len(self.history) if self.history else simulated_m

                # 更新距离（线程安全）
                with self.lock:
                    self.distance = avg_distance

                time.sleep(0.1)  # 模拟10次/秒采样
            except Exception as e:
                print(f"模拟超声波错误: {e}")
                time.sleep(0.1)

    def get_distance(self):
        """获取当前距离（与真实类接口一致）"""
        with self.lock:
            return self.distance

    def stop(self):
        """停止模拟线程"""
        self.running = False
        self.thread.join()


# --------------------------
# 2. 语音播报与初始化（复用）
# --------------------------
speaker = win32com.client.Dispatch("SAPI.SpVoice")
for voice in speaker.GetVoices():
    if "Chinese" in voice.GetDescription() or "中文" in voice.GetDescription():
        speaker.Voice = voice
        break
speaker.Rate = 2  # 语速
speak_lock = Lock()


def speak_async(text):
    with speak_lock:
        try:
            speaker.Speak(text)
        except Exception as e:
            print(f"语音播报错误: {e}")


# --------------------------
# 3. 类别配置与参数（复用）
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
    "source": 0,
    "show": True,
    "stream": True,
    "conf": 0.7,
    "imgsz": 480,
    "device": 0,
    "verbose": False
}


# --------------------------
# 4. 核心参数与逻辑（复用）
# --------------------------
def is_in_ultrasonic_region(box, img_width=640):
    x1, _, x2, _ = box
    center_x = (x1 + x2) / 2
    left_bound = img_width * 0.2
    right_bound = img_width * 0.8
    return left_bound <= center_x <= right_bound


OBSTACLE_THRESHOLD = 1.5  # 距离≤1.5米视为障碍物
last_speak_time = 0
speak_interval = 1.5
frame_count = 0


# --------------------------
# 5. 主循环（复用，无需修改）
# --------------------------
if __name__ == "__main__":
    ultrasonic = UltrasonicSensor()  # 初始化模拟传感器
    try:
        for result in model.predict(**infer_params):
            frame_count += 1
            current_time = time.time()
            img_width = result.orig_shape[1]
            current_obstacles = []

            current_distance = ultrasonic.get_distance()  # 读取模拟距离

            # 解析YOLO结果
            for box in result.boxes:
                cls = model.names[int(box.cls)]
                if cls not in class_config:
                    continue
                box_xyxy = box.xyxy[0].tolist()
                if is_in_ultrasonic_region(box_xyxy, img_width):
                    current_obstacles.append((cls, box_xyxy))

            # 障碍物播报逻辑
            if current_distance <= OBSTACLE_THRESHOLD and current_obstacles:
                obstacle_counts = {}
                for cls, _ in current_obstacles:
                    obstacle_counts[cls] = obstacle_counts.get(cls, 0) + 1

                speak_parts = []
                for cls, count in obstacle_counts.items():
                    cname, unit = class_config[cls]
                    speak_parts.append(f"{cname}{count}{unit}")
                distance_text = f"前方{current_distance:.1f}米处"
                speak_text = f"{distance_text}有：{', '.join(speak_parts)}"

                if current_time - last_speak_time > speak_interval:
                    print(speak_text)
                    threading.Thread(target=speak_async, args=(speak_text,), daemon=True).start()
                    last_speak_time = current_time

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        ultrasonic.stop()
        cv2.destroyAllWindows()
        print("检测结束")
