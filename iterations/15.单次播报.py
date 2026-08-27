from ultralytics import YOLO
import cv2
import numpy as np
import time
from datetime import datetime
import pyttsx3

# --------------------------
# 1. 颜色识别工具类（无修改）
# --------------------------
class ColorDetector:
    def __init__(self):
        self.color_ranges = {
            "Red": [(0, 80, 50), (10, 255, 255), (170, 80, 50), (180, 255, 255)],
            "Orange": [(11, 80, 50), (25, 255, 255)],
            "Yellow": [(26, 80, 50), (34, 255, 255)],
            "Green": [(35, 80, 50), (77, 255, 255)],
            "Blue": [(100, 80, 50), (124, 255, 255)],
            "Purple": [(125, 80, 50), (150, 255, 255)],
            "Black": [(0, 0, 0), (180, 255, 60)],
            "White": [(0, 0, 180), (180, 50, 255)]
        }

    def get_dominant_color(self, roi):
        if roi is None or roi.size == 0:
            return "Unknown"
        roi_blur = cv2.GaussianBlur(roi, (5, 5), 0)
        hsv_roi = cv2.cvtColor(roi_blur, cv2.COLOR_BGR2HSV)
        hsv_roi = cv2.resize(hsv_roi, (50, 50))
        height, width = hsv_roi.shape[:2]
        total_pixels = height * width
        if total_pixels == 0:
            return "Unknown"

        max_count = 0
        dominant_color = "Unknown"
        for color, ranges in self.color_ranges.items():
            mask = None
            if color == "Red":
                lower1, upper1, lower2, upper2 = ranges
                mask1 = cv2.inRange(hsv_roi, np.array(lower1), np.array(upper1))
                mask2 = cv2.inRange(hsv_roi, np.array(lower2), np.array(upper2))
                mask = cv2.bitwise_or(mask1, mask2)
            else:
                lower, upper = ranges
                mask = cv2.inRange(hsv_roi, np.array(lower), np.array(upper))
            color_pixels = cv2.countNonZero(mask)
            if color_pixels / total_pixels > 0.2 and color_pixels > max_count:
                max_count = color_pixels
                dominant_color = color

        if dominant_color == "Unknown":
            avg_brightness = np.mean(hsv_roi[:, :, 2])
            dominant_color = "Light" if avg_brightness > 200 else "Dark" if avg_brightness < 50 else "Unknown"
        return dominant_color

# --------------------------
# 2. TTS语音引擎（核心修复：每次播报创建独立实例，避免状态残留）
# --------------------------
def init_tts():
    """初始化TTS引擎（每次播报调用，避免全局状态干扰）"""
    try:
        engine = pyttsx3.init()
        # 配置中文语音包
        chinese_voice = None
        voices = engine.getProperty('voices')
        for voice in voices:
            if "zh" in voice.id.lower() or "chinese" in voice.name.lower():
                chinese_voice = voice
                break
        if chinese_voice:
            engine.setProperty('voice', chinese_voice.id)
        # 配置语速和音量
        engine.setProperty('rate', 150)  # 适中语速
        engine.setProperty('volume', 1.0)  # 最大音量
        return engine
    except Exception as e:
        print(f"❌ TTS引擎初始化失败：{e}")
        return None

def tts_speak(text):
    """每次播报创建新引擎实例，解决单次播报问题"""
    if not text:
        return
    # 每次播报都重新初始化引擎
    engine = init_tts()
    if not engine:
        print(f"❌ 语音播报失败：引擎未初始化，仅文字输出：{text}")
        return
    try:
        print(f"🗣️  语音播报：{text}")
        engine.say(text)
        engine.runAndWait()
        engine.stop()  # 播报完成后关闭引擎
        del engine  # 销毁实例，避免资源占用
    except Exception as e:
        print(f"❌ 语音播报异常：{e}，仅文字输出：{text}")
    finally:
        time.sleep(0.2)  # 短暂间隔，避免引擎创建过快

# --------------------------
# 3. 核心配置（无修改）
# --------------------------
MODEL_PATH = "E:/AIglasses/rod_yolo26s_aug/weights/best.pt"  # 改为你的模型路径
try:
    model = YOLO(MODEL_PATH)
    print(f"\n✅ YOLO模型加载成功：{MODEL_PATH}")
except Exception as e:
    print(f"❌ 模型加载失败：{e}")
    exit()

INFER_PARAMS = {
    "source": 0,  # 摄像头索引：0=内置，1=外接
    "show": False,
    "stream": True,
    "conf": 0.5,  # 置信度阈值
    "imgsz": 640,  # 检测分辨率
    "device": 0,  # 0=GPU，-1=CPU
    "verbose": False
}

# 核心参数
color_detector = ColorDetector()
final_entities = []  # 永久去重的实体列表
temp_entities = []   # 5秒内的临时实体列表
FRAME_SKIP = 1
frame_counter = 0
IOU_THRESHOLD = 0.4
BROADCAST_INTERVAL = 5  # 5秒汇总间隔
last_broadcast_time = time.time()  # 上一次播报时间

# 启动时间
start_time = time.time()
start_time_str = datetime.fromtimestamp(start_time).strftime("%Y-%m-%d %H:%M:%S")

# --------------------------
# 4. 工具函数（无修改）
# --------------------------
def is_same_entity(new_box, new_cls, new_color, existing_entities):
    """IOU+类别+颜色判断是否为同一实体"""
    x1, y1, x2, y2 = new_box
    new_area = (x2 - x1) * (y2 - y1)
    for (cls, color, box) in existing_entities:
        if cls != new_cls or color != new_color:
            continue
        ex1, ey1, ex2, ey2 = box
        inter_x1 = max(x1, ex1)
        inter_y1 = max(y1, ey1)
        inter_x2 = min(x2, ex2)
        inter_y2 = min(y2, ey2)
        inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
        union_area = new_area + (ex2 - ex1)*(ey2 - ey1) - inter_area
        iou = inter_area / union_area if union_area > 0 else 0
        if iou >= IOU_THRESHOLD:
            return True
    return False

def generate_summary_text(entities):
    """生成5秒汇总的播报文案"""
    if not entities:
        return ""
    entity_count = {}
    for cls, color, _ in entities:
        key = (cls, color)
        entity_count[key] = entity_count.get(key, 0) + 1
    summary_parts = []
    for (cls, color), count in entity_count.items():
        chinese_cls, unit = CLASS_CONFIG[cls]
        cn_color = COLOR_CN_MAP[color]
        part = f"{chinese_cls}{count}{unit}" if cls == "person" else f"{cn_color}{chinese_cls}{count}{unit}"
        summary_parts.append(part)
    return f"检测到{summary_parts[0]}" if len(summary_parts) == 1 else f"检测到：{''.join(summary_parts)}"

# --------------------------
# 5. 中英文映射表（无修改）
# --------------------------
CLASS_CONFIG = {
    "person": ("人", "个"),
    "bicycle": ("自行车", "辆"),
    "motorcycle": ("摩托车", "辆"),
    "car": ("汽车", "辆"),
    "bus": ("公交车", "辆"),
    "truck": ("卡车", "辆"),
    "bench": ("长椅", "张"),
    "bird": ("鸟", "只"),
    "cat": ("猫", "只"),
    "dog": ("狗", "只"),
    "backpack": ("背包", "个"),
    "umbrella": ("雨伞", "把"),
    "handbag": ("手提包", "个"),
    "suitcase": ("行李箱", "个"),
    "bottle": ("瓶子", "个"),
    "cup": ("杯子", "个"),
    "chair": ("椅子", "把"),
    "couch": ("沙发", "个"),
    "potted plant": ("盆栽植物", "盆"),
    "dining table": ("餐桌", "张"),
    "toilet": ("马桶", "个"),
    "tv": ("电视机", "台"),
    "laptop": ("笔记本电脑", "台"),
    "cell phone": ("手机", "台"),
    "refrigerator": ("冰箱", "台"),
    "book": ("书", "本"),
    "clock": ("时钟", "个")
}

COLOR_CN_MAP = {
    "Red": "红色",
    "Orange": "橙色",
    "Yellow": "黄色",
    "Green": "绿色",
    "Blue": "蓝色",
    "Purple": "紫色",
    "Black": "黑色",
    "White": "白色",
    "Unknown": "未知颜色",
    "Light": "浅色",
    "Dark": "深色"
}

# --------------------------
# 6. 主循环（保留5秒汇总，修复语音单次输出问题）
# --------------------------
def main():
    global frame_counter, final_entities, temp_entities, last_broadcast_time

    print("\n" + "="*60)
    print("=== 导盲设备检测程序（修复语音单次输出）启动 ===")
    print(f"启动时间：{start_time_str}")
    print(f"摄像头索引：{INFER_PARAMS['source']}")
    print(f"播报间隔：{BROADCAST_INTERVAL}秒，按 'q' 停止")
    print("="*60 + "\n")

    try:
        for result in model.predict(**INFER_PARAMS):
            frame_counter += 1
            if frame_counter % (FRAME_SKIP + 1) != 0:
                continue

            frame = result.orig_img
            img_height, img_width = frame.shape[:2]

            # 遍历检测目标
            for box in result.boxes:
                cls_idx = int(box.cls)
                cls_name = result.names[cls_idx]
                conf = box.conf[0].item()
                if conf < INFER_PARAMS["conf"] or cls_name not in CLASS_CONFIG:
                    continue

                # 目标框坐标
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                target_box = (max(0, x1), max(0, y1), min(img_width, x2), min(img_height, y2))

                # 颜色识别
                target_color = "Unknown" if cls_name == "person" else color_detector.get_dominant_color(frame[target_box[1]:target_box[3], target_box[0]:target_box[2]])

                # 新实体判断
                if not is_same_entity(target_box, cls_name, target_color, final_entities):
                    final_entities.append((cls_name, target_color, target_box))
                    temp_entities.append((cls_name, target_color, target_box))
                    cn_cls = CLASS_CONFIG[cls_name][0]
                    print(f"📌 检测到新实体：{COLOR_CN_MAP[target_color]}{cn_cls}（置信度：{conf:.2f}）")

                # 绘制标注框
                label = f"{cls_name} | {target_color} | conf: {conf:.2f}"
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
                cv2.rectangle(frame, (x1, y1-label_h-5), (x1+label_w, y1), (0,0,0), -1)
                cv2.putText(frame, label, (x1, y1-2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,255), 1)

            # 5秒汇总播报
            current_time = time.time()
            if current_time - last_broadcast_time >= BROADCAST_INTERVAL:
                if temp_entities:
                    summary_text = generate_summary_text(temp_entities)
                    tts_speak(summary_text)  # 每次调用新引擎实例
                    temp_entities.clear()
                last_broadcast_time = current_time

            # 显示画面
            cv2.imshow("目标检测帧", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("\n🛑 用户停止程序，处理剩余实体...")
                break

    except Exception as e:
        print(f"\n❌ 程序错误：{e}")
    finally:
        # 兜底播报剩余实体
        if temp_entities:
            print("\n📢 兜底播报：")
            tts_speak(generate_summary_text(temp_entities))

        # 释放资源
        cv2.destroyAllWindows()
        print("\n✅ 资源已释放，程序退出")

        # 结果汇总
        end_time = time.time()
        print("\n" + "="*60)
        print(f"运行时长：{round(end_time - start_time, 2)}秒")
        print(f"累计检测实体数：{len(final_entities)}个")
        print("="*60)

if __name__ == "__main__":
    main()