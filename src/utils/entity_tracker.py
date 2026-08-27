IOU_THRESHOLD = 0.4

def is_same_entity(new_box, new_cls, new_color, existing_entities):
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

def generate_summary_text(entities):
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