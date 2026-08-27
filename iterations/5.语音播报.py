from ultralytics import YOLO
import cv2
import pyttsx3  # 文本转语音库
import time  # 控制语音播报频率

# 初始化语音引擎
engine = pyttsx3.init()
# 设置语音速率（默认200，可调整）
engine.setProperty('rate', 180)
# 设置音量（0.0-1.0）
engine.setProperty('volume', 0.9)

# 加载模型（确保本地模型路径正确）
model = YOLO("E:/AIglasses/rod_yolo26s_aug/weights/best.pt")

# 记录上次播报时间，避免频繁重复播报
last_speak_time = 0
# 记录最近播报的目标，避免重复
last_detected = set()

# 实时检测
results = model.predict(
    source=0,  # 摄像头索引（根据实际情况修改）
    show=True,
    stream=True,
    conf=0.5  # 只播报置信度>50%的目标
)

print("实时检测已启动，按 Q 键退出...")

for result in results:
    # 获取当前时间
    current_time = time.time()
    # 检测到的目标集合
    current_detected = set()

    # 解析检测结果
    for box in result.boxes:
        # 获取类别名称（如"person"、"car"等）
        cls_name = model.names[int(box.cls)]
        current_detected.add(cls_name)

    # 每2秒播报一次新目标（避免频繁播报）
    if current_time - last_speak_time > 2 and current_detected:
        # 只播报新增的目标（可选逻辑）
        new_objects = current_detected - last_detected
        if new_objects:
            # 构建播报文本
            speak_text = f"检测到：{', '.join(new_objects)}"
            print(speak_text)  # 控制台打印
            engine.say(speak_text)  # 语音播报
            engine.runAndWait()  # 执行播报

            # 更新记录
            last_speak_time = current_time
            last_detected = current_detected.copy()

    # 按Q键退出
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 释放资源
cv2.destroyAllWindows()
engine.stop()  # 停止语音引擎
print("检测结束")
