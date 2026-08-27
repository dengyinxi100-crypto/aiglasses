from ultralytics import YOLO
import cv2
import time
import win32com.client
import threading  # 新增：多线程处理语音播报
from threading import Lock  # 确保语音播报线程安全

# 1. 初始化中文语音（线程安全处理）
speaker = win32com.client.Dispatch("SAPI.SpVoice")
for voice in speaker.GetVoices():
    if "Chinese" in voice.GetDescription() or "中文" in voice.GetDescription():
        speaker.Voice = voice
        break
speaker.Rate = 2  # 语速
speak_lock = Lock()  # 语音播报锁，避免多线程冲突


# 2. 非阻塞语音播报函数（单独线程执行）
def speak_async(text):
    """在后台线程执行语音播报，不阻塞主线程"""
    with speak_lock:  # 确保同一时间只有一个语音在播放
        try:
            speaker.Speak(text)
        except Exception as e:
            print(f"语音播报错误: {e}")


# 3. 类别配置（精简结构）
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


# 4. 加载模型与推理参数（优先保证速度）
model = YOLO("E:/AIglasses/rod_yolo26s_aug/weights/best.pt")  # 可更换其他yolo模型
infer_params = {
    "source": 0,
    "show": True,
    "stream": True,
    "conf": 0.5,   #预测值大于50%，可更改
    "imgsz": 480,  # 若卡顿，可降至320（320x320）
    "device": 0,   # 确保GPU加速，无GPU则用"cpu"
    "verbose": False
}


# 5. 核心控制变量
last_speak_time = 0
speak_interval = 2  # 播报间隔
frame_count = 0

# 目标追踪参数
disappear_threshold = 10
iou_threshold = 0.3
active_targets = {}
history_counts = {}


print("非阻塞播报模式启动，按 Q 键退出...")


# 6. IOU计算函数
def calculate_iou(box1, box2):
    x1, y1, x2, y2 = box1
    px1, py1, px2, py2 = box2
    inter_x1 = max(x1, px1)
    inter_y1 = max(y1, py1)
    inter_x2 = min(x2, px2)
    inter_y2 = min(y2, py2)
    inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
    area1 = (x2 - x1) * (y2 - y1)
    area2 = (px2 - px1) * (py2 - py1)
    union_area = area1 + area2 - inter_area
    return inter_area / union_area if union_area > 0 else 0


# 7. 主循环
for result in model.predict(**infer_params):
    frame_count += 1
    current_time = time.time()
    current_boxes = []

    # 8. 解析当前帧目标
    for box in result.boxes:
        cls = model.names[int(box.cls)]
        current_boxes.append((cls, box.xyxy[0].tolist()))


    # 9. 目标匹配与消失检测
    for tid in active_targets:
        active_targets[tid] = (active_targets[tid][0], active_targets[tid][1], active_targets[tid][2] + 1)

    matched_ids = set()
    for cls, xyxy in current_boxes:
        best_tid = None
        best_iou = 0.0
        for tid in active_targets:
            if tid in matched_ids:
                continue
            t_cls, t_box, _ = active_targets[tid]
            if t_cls != cls:
                continue
            iou = calculate_iou(xyxy, t_box)
            if iou > best_iou and iou > iou_threshold:
                best_iou = iou
                best_tid = tid

        if best_tid:
            active_targets[best_tid] = (cls, xyxy, 0)
            matched_ids.add(best_tid)
        else:
            new_id = f"{cls}_{frame_count}_{len(active_targets)}"
            active_targets[new_id] = (cls, xyxy, 0)
            matched_ids.add(new_id)


    # 10. 移除消失目标
    to_remove = [tid for tid in active_targets if active_targets[tid][2] >= disappear_threshold]
    for tid in to_remove:
        del active_targets[tid]


    # 11. 统计当前数量
    current_counts = {}
    for tid in active_targets:
        cls = active_targets[tid][0]
        current_counts[cls] = current_counts.get(cls, 0) + 1


    # 12. 检测数量变化并触发非阻塞播报
    changed = False
    speak_parts = []
    for cls in current_counts:
        current = current_counts[cls]
        history = history_counts.get(cls, 0)
        if current != history or (history == 0 and current > 0):
            changed = True
            cname, unit = class_config.get(cls, (cls, "个"))
            speak_parts.append(f"{cname}{current}{unit}")

    for cls in list(history_counts.keys()):
        if cls not in current_counts and history_counts[cls] > 0:
            changed = True
            history_counts[cls] = 0


    # 13. 启动后台线程播报（核心：不阻塞主线程）
    if changed and speak_parts and (current_time - last_speak_time > speak_interval):
        speak_text = f"检测到：{', '.join(speak_parts)}"
        print(speak_text)
        # 启动新线程执行语音播报，主线程继续处理视频
        threading.Thread(target=speak_async, args=(speak_text,), daemon=True).start()
        last_speak_time = current_time
        history_counts.update(current_counts)


    # 14. 退出逻辑
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


cv2.destroyAllWindows()
print("检测结束")
