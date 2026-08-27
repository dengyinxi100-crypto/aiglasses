from ultralytics import YOLO
import cv2
import time
import win32com.client

# 1. 初始化中文语音
speaker = win32com.client.Dispatch("SAPI.SpVoice")
for voice in speaker.GetVoices():
    if "Chinese" in voice.GetDescription() or "中文" in voice.GetDescription():
        speaker.Voice = voice
        break
speaker.Rate = 2  # 语速

# 2. 类别中英文映射（关键：将模型输出的英文转为中文）
class_mapping = {
    "person": "人",
    "car": "汽车",
    "bicycle": "自行车",
    "motorcycle": "摩托车",
    "chair": "椅子",
    "table": "桌子",
    "cup": "杯子",
    "cell phone": "手机",
    "dog": "狗",
    "cat": "猫"
    # 可根据需要补充其他类别
}

# 3. 加载模型与推理参数
model = YOLO("E:/AIglasses/rod_yolo26s_aug/weights/best.pt")
infer_params = {
    "source": 0,
    "show": True,
    "stream": True,
    "conf": 0.6,
    "imgsz": 480,
    "device": 0  # GPU加速
}

# 4. 控制变量（记录已播报的类别，而非具体数量）
last_speak_time = 0
speak_interval = 1.5
frame_skip = 1
frame_count = 0
last_detected_classes = set()  # 已播报过的类别集合（如{"person", "car"}）

print("快速检测已启动，按 Q 键退出...")

# 5. 主循环
for result in model.predict(**infer_params):
    frame_count += 1
    if frame_count % (frame_skip + 1) != 0:
        continue

    current_time = time.time()
    current_counts = {}  # 统计当前各类别数量：{类别: 数量}

    # 6. 解析结果并统计数量（核心：记录每个类别的出现次数）
    for box in result.boxes:
        cls_name = model.names[int(box.cls)]  # 英文类别名（如"person"）
        # 统计数量（同一类别多次出现则累加）
        current_counts[cls_name] = current_counts.get(cls_name, 0) + 1

    # 7. 筛选新增类别（之前未播报过的类别）
    current_classes = set(current_counts.keys())
    new_classes = current_classes - last_detected_classes  # 新增类别

    # 8. 语音播报（新增类别+数量，用中文）
    if new_classes and (current_time - last_speak_time > speak_interval):
        speak_parts = []
        for cls in new_classes:
            count = current_counts[cls]  # 该类别的数量（如2）
            chinese_name = class_mapping.get(cls, cls)  # 转为中文（如"人"）
            speak_parts.append(f"{count}个{chinese_name}")  # 如"2个人"

        speak_text = f"检测到：{', '.join(speak_parts)}"
        print(speak_text)
        speaker.Speak(speak_text)

        # 更新记录（标记这些类别为已播报）
        last_speak_time = current_time
        last_detected_classes.update(new_classes)

    # 9. 退出逻辑
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()
print("检测结束")