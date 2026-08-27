from ultralytics import YOLO
import cv2
import pyttsx3
import time
import threading

# 初始化语音引擎
engine = pyttsx3.init()
engine.setProperty('rate', 180)  # 语速
engine.setProperty('volume', 0.9)  # 音量

# 切换中文语音
voices = engine.getProperty('voices')
for voice in voices:
    if "Chinese" in voice.name or "中文" in voice.name:
        engine.setProperty('voice', voice.id)
        break


# 异步语音播报函数（确保线程正确执行）
def speak_async(text):
    def run():
        engine.say(text)
        engine.runAndWait()

    threading.Thread(target=run, daemon=True).start()


# 加载模型
model = YOLO("E:/AIglasses/rod_yolo26s_aug/weights/best.pt")

# 语音播报控制变量（调整间隔为1.5秒，更频繁同步）
last_speak_time = 0
# 取消“新增目标”限制，改为定期播报当前所有目标

# 实时检测配置
results = model.predict(
    source=0,
    show=True,
    stream=True,
    conf=0.5
)

print("实时检测已启动，按 Q 键退出...")

for result in results:
    current_time = time.time()
    current_detected = set()

    # 解析检测结果
    boxes = result.boxes
    for box in boxes:
        cls_name = model.names[int(box.cls)]
        current_detected.add(cls_name)
        print(f"检测到：{cls_name}，置信度：{box.conf.item():.2f}，坐标：{box.xyxy.tolist()}")

    # 语音播报：每1.5秒同步当前所有目标（去掉“新增”限制，确保持续输出）
    if current_time - last_speak_time > 1.5 and current_detected:
        speak_text = f"当前检测到：{', '.join(current_detected)}"
        print(speak_text)
        speak_async(speak_text)  # 异步播报，不阻塞

        last_speak_time = current_time  # 更新时间戳

    # 按Q键退出
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 释放资源
cv2.destroyAllWindows()
engine.stop()
print("检测结束")