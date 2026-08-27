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

# 2. 类别配置（中文名称+量词）
class_config = {
    "person": {"name": "人", "unit": "个"},
    "car": {"name": "汽车", "unit": "辆"},
    "bicycle": {"name": "自行车", "unit": "辆"},
    "motorcycle": {"name": "摩托车", "unit": "辆"},
    "chair": {"name": "椅子", "unit": "把"},
    "table": {"name": "桌子", "unit": "张"},
    "cell phone": {"name": "手机", "unit": "台"}
}

# 3. 加载模型与推理参数
model = YOLO("E:/AIglasses/rod_yolo26s_aug/weights/best.pt")      #可更换其他yolo模型
infer_params = {
    "source": 0,
    "show": True,
    "stream": True,
    "conf": 0.5,
    "imgsz": 480,
    "device": 0  # 未配置GPU则改为"cpu"
}

# 4. 核心控制变量（修复重现不播报的关键）
last_speak_time = 0
speak_interval = 2  # 基础播报间隔
frame_skip = 0
frame_count = 0

# 目标追踪参数
disappear_threshold = 10  # 连续10帧未出现视为消失
iou_threshold = 0.3  # IOU匹配阈值
active_targets = {}  # {目标ID: (类别, 边界框, 连续消失帧数)}
history_counts = {}  # 上次播报的数量：{类别: 数量}
last_seen = {}  # 记录类别最后出现的帧（用于检测重现）

print("修复重现播报问题，按 Q 键退出...")


# 5. IOU计算函数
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


# 6. 主循环
for result in model.predict(**infer_params):
    frame_count += 1
    if frame_skip > 0 and frame_count % (frame_skip + 1) != 0:
        continue

    current_time = time.time()
    current_boxes = []  # 当前帧目标：[(类别, 边界框), ...]

    # 7. 解析当前帧目标
    for box in result.boxes:
        cls = model.names[int(box.cls)]
        xyxy = box.xyxy[0].tolist()
        current_boxes.append((cls, xyxy))

    # 8. 目标匹配与消失检测
    # 先标记所有历史目标为"未匹配"
    for tid in active_targets:
        cls, box, cnt = active_targets[tid]
        active_targets[tid] = (cls, box, cnt + 1)

    # 匹配当前目标与历史目标
    matched_ids = set()
    for cls, xyxy in current_boxes:
        best_iou = 0
        best_tid = None
        for tid in active_targets:
            if tid in matched_ids:
                continue
            t_cls, t_box, t_cnt = active_targets[tid]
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
            new_id = f"{cls}_{int(time.time() * 1000)}_{len(active_targets)}"
            active_targets[new_id] = (cls, xyxy, 0)
            matched_ids.add(new_id)

    # 9. 移除真正消失的目标，并记录最后出现时间
    to_remove = []
    for tid in active_targets:
        cls, _, cnt = active_targets[tid]
        if cnt >= disappear_threshold:
            to_remove.append(tid)
            last_seen[cls] = frame_count  # 记录该类别最后消失的帧

    for tid in to_remove:
        del active_targets[tid]

    # 10. 统计当前各类别数量
    current_counts = {}
    for tid in active_targets:
        cls = active_targets[tid][0]
        current_counts[cls] = current_counts.get(cls, 0) + 1

    # 11. 检测数量变化（核心修复：新增"消失后重现"的判断）
    changed = False
    speak_parts = []
    # 检查现有类别的变化
    for cls in current_counts:
        current = current_counts[cls]
        history = history_counts.get(cls, 0)

        # 两种情况需要播报：
        # 1. 数量变化（如1→2）
        # 2. 消失后重现（历史为0且当前>0）
        is_reappear = (history == 0 and current > 0)
        if current != history or is_reappear:
            changed = True
            cfg = class_config.get(cls, {"name": cls, "unit": "个"})
            speak_parts.append(f"{cfg['name']}{current}{cfg['unit']}")

    # 检查消失的类别（更新历史但不播报）
    for cls in history_counts:
        if cls not in current_counts and history_counts[cls] > 0:
            changed = True

    # 12. 语音播报（数量变化或重现时）
    if changed and speak_parts and (current_time - last_speak_time > speak_interval):
        speak_text = f"检测到：{', '.join(speak_parts)}"
        print(speak_text)
        speaker.Speak(speak_text)
        last_speak_time = current_time
        # 更新历史数量
        history_counts = current_counts.copy()

    # 13. 退出逻辑
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()
print("检测结束")
