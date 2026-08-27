from ultralytics import YOLO
import cv2
import numpy as np
import time
from datetime import datetime

# --------------------------
# 1. 颜色识别工具类（返回英文颜色，避免标注框乱码）
# --------------------------
class ColorDetector:
    def __init__(self):
        # 颜色范围键为英文，标注框显示无乱码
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
            color_ratio = color_pixels / total_pixels

            if color_ratio > 0.2 and color_pixels > max_count:
                max_count = color_pixels
                dominant_color = color

        if dominant_color == "Unknown":
            avg_brightness = np.mean(hsv_roi[:, :, 2])
            if avg_brightness > 200:
                dominant_color = "Light"
            elif avg_brightness < 50:
                dominant_color = "Dark"

        return dominant_color

# --------------------------
# 2. 核心配置（保留原功能，无修改）
# --------------------------
MODEL_PATH = "E:/AIglasses/rod_yolo26s_aug/weights/best.pt"
try:
    model = YOLO(MODEL_PATH)
    print(f"YOLO模型加载成功：{MODEL_PATH}")
except Exception as e:
    print(f"模型加载失败：{e}")
    exit()

INFER_PARAMS = {
    "source": 1,  # 摄像头索引，0=内置，1=外接（可根据实际调整）
    "show": False,
    "stream": True,
    "conf": 0.4,  # 置信度阈值，减少误检
    "imgsz": 480,
    "device": 0,  # 0=GPU，-1=CPU（无GPU请改为-1）
    "verbose": False
}

# 核心参数（指纹去重，避免重复记录同一实体）
color_detector = ColorDetector()
final_entities = dict()  # 存储唯一实体：{指纹: 中文描述}
FRAME_SKIP = 2  # 跳帧处理，减少计算量（每3帧处理1次）
frame_counter = 0
current_frame_fingerprints = set()  # 当前帧实体指纹缓存

# 时间记录：程序启动信息
start_time = time.time()
start_time_str = datetime.fromtimestamp(start_time).strftime("%Y-%m-%d %H:%M:%S")

# --------------------------
# 3. 核心工具：生成实体唯一指纹（无修改）
# --------------------------
def get_entity_fingerprint(cls_name, color, box, img_width, img_height):
    """生成实体唯一指纹，抗轻微移动，避免重复记录"""
    x1, y1, x2, y2 = box
    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2
    # 画面分为6个区域（2x3），容错轻微移动
    region_x = int(center_x / (img_width / 3))
    region_y = int(center_y / (img_height / 2))
    return (cls_name, color, region_x, region_y)

# --------------------------
# 4. 映射表（中英文转换，核心：标注英文，输出中文）
# --------------------------
# YOLO类别：英文→中文+单位
CLASS_CONFIG = {
    "person": ("人", "个"),
    "bicycle": ("自行车", "辆"),
    "motorcycle": ("摩托车", "辆"),
    "car": ("汽车", "辆"),
    "bus": ("公交车", "辆"),
    "truck": ("卡车", "辆"),
    "traffic light": ("交通信号灯", "个"),
    "fire hydrant": ("消防栓", "个"),
    "stop sign": ("停止标志", "个"),
    "bench": ("长椅", "张"),
    "bird": ("鸟", "只"),
    "cat": ("猫", "只"),
    "dog": ("狗", "只"),
    "horse": ("马", "匹"),
    "backpack": ("背包", "个"),
    "umbrella": ("雨伞", "把"),
    "handbag": ("手提包", "个"),
    "suitcase": ("行李箱", "个"),
    "skateboard": ("滑板", "个"),
    "bottle": ("瓶子", "个"),
    "cup": ("杯子", "个"),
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
    "refrigerator": ("冰箱", "台"),
    "book": ("书", "本"),
    "clock": ("时钟", "个"),
    "vase": ("花瓶", "个"),
    "scissors": ("剪刀", "把"),
    "teddy bear": ("泰迪熊", "个"),
    "hair drier": ("吹风机", "个"),
    "toothbrush": ("牙刷", "把")
}

# 颜色：英文→中文（标注框英文，最终输出中文）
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
# 5. 主循环（完整无乱码，标注英文，输出中文）
# --------------------------
def main():
    global frame_counter, final_entities, current_frame_fingerprints

    print("\n=== 导盲设备检测程序启动 ===")
    print(f"启动时间：{start_time_str}")
    print(f"摄像头索引：{INFER_PARAMS['source']}")
    print(f"检测置信度：{INFER_PARAMS['conf']}")
    print("规则：同一实体仅记录一次，按 'q' 停止并输出中文结果\n")

    try:
        for result in model.predict(**INFER_PARAMS):
            frame_counter += 1
            # 跳帧处理，减少计算量和重复检测
            if frame_counter % (FRAME_SKIP + 1) != 0:
                continue

            frame = result.orig_img
            img_height, img_width = frame.shape[:2]
            current_frame_fingerprints.clear()  # 重置当前帧指纹缓存

            # 遍历所有检测到的目标
            for box in result.boxes:
                cls_idx = int(box.cls)
                cls_name = result.names[cls_idx]
                conf = box.conf[0].item()  # 提取置信度（0-1浮点数）

                # 过滤低置信度和未配置的类别
                if conf < INFER_PARAMS["conf"] or cls_name not in CLASS_CONFIG:
                    continue

                # 目标框坐标（边界校验，防止超出图像范围）
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                x1, y1, x2, y2 = max(0, x1), max(0, y1), min(img_width, x2), min(img_height, y2)
                target_box = (x1, y1, x2, y2)

                # 颜色识别（人不识别颜色，返回英文）
                target_color = "Unknown"
                if cls_name != "person":
                    roi = frame[y1:y2, x1:x2]
                    target_color = color_detector.get_dominant_color(roi)

                # 生成实体指纹（唯一标识，防止重复）
                entity_fingerprint = get_entity_fingerprint(cls_name, target_color, target_box, img_width, img_height)

                # 生成最终中文描述（英文颜色→中文，英文类别→中文）
                chinese_cls, unit = CLASS_CONFIG[cls_name]
                cn_color = COLOR_CN_MAP.get(target_color, "未知颜色")
                entity_desc = f"{cn_color}{chinese_cls}1{unit}" if cls_name != "person" else f"{chinese_cls}1{unit}"

                # 唯一记录逻辑：仅新增未出现过的实体
                current_frame_fingerprints.add(entity_fingerprint)
                if entity_fingerprint not in final_entities:
                    final_entities[entity_fingerprint] = entity_desc
                    print(f"检测到新实体：{entity_desc}（置信度：{conf:.2f}）")

                # --------------------------
                # 绘制无乱码标注框（全英文：类别+颜色+置信度）
                # --------------------------
                # 1. 格式化英文标签（无中文，避免乱码）
                label = f"{cls_name} | {target_color} | conf: {conf:.2f}"
                # 2. 绘制红色目标框
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                # 3. 计算标签尺寸，确保背景框完全覆盖
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.45
                font_thickness = 1
                (label_width, label_height), baseline = cv2.getTextSize(label, font, font_scale, font_thickness)
                # 4. 坐标校验，防止标签超出图像边界
                label_x = max(0, min(x1, img_width - label_width))
                label_y = max(label_height + 5, y1)
                # 5. 绘制黑色背景框（提升文字可读性）
                cv2.rectangle(
                    frame,
                    (label_x, label_y - label_height - baseline),
                    (label_x + label_width, label_y + baseline),
                    (0, 0, 0),
                    -1
                )
                # 6. 绘制白色文字（抗锯齿，清晰无乱码）
                cv2.putText(
                    frame,
                    label,
                    (label_x, label_y - baseline),
                    font,
                    font_scale,
                    (255, 255, 255),
                    font_thickness,
                    cv2.LINE_AA
                )

            # 显示检测画面（无乱码标注）
            cv2.imshow("Blind Guide Detector (English Label | Chinese Result)", frame)

            # 按 'q' 停止程序，汇总结果
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("\n用户触发停止，正在汇总中文检测结果...")
                break

    except Exception as e:
        print(f"\n程序运行错误：{e}")
    finally:
        # 释放所有资源
        cv2.destroyAllWindows()
        # 计算程序运行时长
        end_time = time.time()
        end_time_str = datetime.fromtimestamp(end_time).strftime("%Y-%m-%d %H:%M:%S")
        run_duration = round(end_time - start_time, 2)

        # --------------------------
        # 最终汇总：纯中文输出结果
        # --------------------------
        print("\n" + "="*50)
        print("导盲设备检测结果汇总（中文）")
        print("="*50)
        print(f"启动时间：{start_time_str}")
        print(f"停止时间：{end_time_str}")
        print(f"运行时长：{run_duration} 秒")
        print(f"检测到的唯一实体数量：{len(final_entities)} 个")
        print("识别到的实体列表（同一实体仅显示一次）：")
        print("-"*50)
        if final_entities:
            for idx, (fp, desc) in enumerate(final_entities.items(), 1):
                print(f"  {idx}. {desc}")
        else:
            print("  未检测到任何有效实体")
        print("="*50)
        print("程序已正常退出")

if __name__ == "__main__":
    main()