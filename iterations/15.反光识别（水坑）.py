import cv2
import numpy as np
from ultralytics import YOLO

# --------------------------
# 1. 昏暗环境自动亮度调节（水坑检测依赖）
# --------------------------
def adjust_brightness(frame):
    """
    昏暗环境自动调亮：
    - 基于灰度图平均亮度判断（<50视为昏暗）
    - HSV空间调节V通道（不改变色相/饱和度，避免颜色失真）
    """
    # 计算画面平均亮度
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    avg_gray = np.mean(gray)
    print(f"当前画面平均亮度：{avg_gray:.1f}")

    if avg_gray < 50:  # 昏暗环境，启动调亮
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        # 亮度增量80，clip确保不超过255（避免过曝）
        v_adjusted = np.clip(v + 80, 0, 255)
        print("画面昏暗，已自动提高亮度")
        # 重组HSV并转回BGR
        hsv_adjusted = cv2.merge((h, s, v_adjusted))
        return cv2.cvtColor(hsv_adjusted, cv2.COLOR_HSV2BGR)
    else:
        return frame  # 亮度正常，返回原帧

# --------------------------
# 2. 核心：水面（水坑）反射检测（含防玻璃误识别）
# --------------------------
def detect_and_mark_puddles(frame, yolo_results):
    """
    优化版水坑检测（含矩形框选+防玻璃误识别）：
    1. 位置过滤：仅检测画面底部30%（地面区域）
    2. 颜色过滤：优先蓝色调反射
    3. 形状过滤：排除规则矩形
    4. 上下文过滤：排除YOLO已识别的玻璃类目标
    5. 可视化：青色矩形框选水坑+文字标注
    """
    frame_height, frame_width = frame.shape[:2]
    puddle_count = 0
    puddle_boxes = []  # 存储水坑框坐标

    # 1. 严格定义地面区域（仅底部30%，避免检测墙面/窗户玻璃）
    ground_y_start = int(frame_height * 0.7)  # 从70%高度开始到画面底部
    ground_roi = frame[ground_y_start:, :]
    if ground_roi.size == 0:
        return frame, puddle_count, puddle_boxes  # 无有效地面区域，直接返回

    # 2. 提取HSV特征（用于颜色+亮度过滤）
    hsv_ground = cv2.cvtColor(ground_roi, cv2.COLOR_BGR2HSV)
    h_ground, s_ground, v_ground = cv2.split(hsv_ground)

    # 3. 高反射亮度过滤（V通道>200，排除低反光区域）
    _, brightness_mask = cv2.threshold(v_ground, 200, 255, cv2.THRESH_BINARY)
    # 高斯模糊去噪（避免小反光点误判）
    brightness_mask = cv2.GaussianBlur(brightness_mask, (5, 5), 0)
    _, brightness_mask = cv2.threshold(brightness_mask, 200, 255, cv2.THRESH_BINARY)

    # 4. 蓝色调过滤（水坑反射天空，玻璃多无蓝色）
    lower_blue = np.array([90, 50, 0])    # 蓝色H范围：90-130，S>50（排除灰白）
    upper_blue = np.array([130, 255, 255])
    blue_mask = cv2.inRange(hsv_ground, lower_blue, upper_blue)
    # 合并亮度+蓝色掩码（仅保留高反光且带蓝色的区域）
    puddle_mask = cv2.bitwise_and(brightness_mask, blue_mask)

    # 5. 获取YOLO检测的玻璃类目标（用于上下文过滤）
    glass_like_classes = {"window", "mirror", "glass", "door"}  # 玻璃相关类别
    glass_boxes = []
    for box in yolo_results.boxes:
        cls_name = yolo_results.names[int(box.cls)]
        if cls_name in glass_like_classes:
            # 转换为画面坐标（x1,y1,x2,y2）
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            glass_boxes.append((x1, y1, x2, y2))

    # 6. 轮廓检测与多特征过滤（核心逻辑）
    contours, _ = cv2.findContours(puddle_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        # 过滤1：小面积区域（<800像素，排除小反光点）
        contour_area = cv2.contourArea(contour)
        if contour_area < 800:
            continue

        # 过滤2：规则矩形形状（玻璃多为矩形，水坑多不规则）
        # 计算矩形度（矩形度=轮廓面积/最小外接矩形面积，越接近1越规则）
        x, y, w, h = cv2.boundingRect(contour)  # 水坑在地面ROI中的局部坐标
        rect_area = w * h
        rectangularity = contour_area / rect_area if rect_area > 0 else 0
        if rectangularity > 0.85:  # 矩形度>0.85视为规则形状，排除
            print(f"排除规则形状区域：面积{contour_area:.0f}，矩形度{rectangularity:.2f}（疑似玻璃）")
            continue

        # 过滤3：与YOLO玻璃类目标重叠（排除玻璃反光）
        # 转换水坑中心坐标到画面全局坐标
        puddle_center_x = x + w//2
        puddle_center_y = ground_y_start + y + h//2  # 地面ROI的y轴偏移
        is_glass_overlap = False
        for (g_x1, g_y1, g_x2, g_y2) in glass_boxes:
            # 检查水坑中心是否在玻璃目标框内
            if g_x1 < puddle_center_x < g_x2 and g_y1 < puddle_center_y < g_y2:
                is_glass_overlap = True
                break
        if is_glass_overlap:
            print(f"排除玻璃重叠区域：中心({puddle_center_x},{puddle_center_y})（疑似玻璃）")
            continue

        # 所有过滤通过：判定为水坑，执行框选+标注
        puddle_count += 1
        # 转换水坑局部坐标到画面全局坐标（关键：用于框选）
        global_x1 = x  # 地面ROI的x轴与画面一致，无需偏移
        global_y1 = ground_y_start + y  # y轴叠加地面起始高度
        global_x2 = x + w
        global_y2 = ground_y_start + y + h
        puddle_boxes.append((global_x1, global_y1, global_x2, global_y2))  # 记录水坑框

        # 1. 矩形框选水坑（青色，线宽3，醒目易见）
        cv2.rectangle(frame, (global_x1, global_y1), (global_x2, global_y2), (255, 255, 0), 3)
        # 2. 文字标注"水坑"（青色背景+白色文字，避免与背景混淆）
        text = "水坑"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.8
        text_thickness = 2
        text_size = cv2.getTextSize(text, font, font_scale, text_thickness)[0]
        # 文字位置：水坑框左上角，偏移10像素
        text_x = global_x1 + 10
        text_y = global_y1 - 10 if global_y1 - 10 > 0 else global_y1 + 30
        # 绘制文字背景（避免文字与画面重叠看不清）
        cv2.rectangle(frame,
                      (text_x - 5, text_y - text_size[1] - 5),
                      (text_x + text_size[0] + 5, text_y + 5),
                      (255, 255, 0), -1)  # 青色填充背景
        # 绘制文字（白色）
        cv2.putText(frame, text, (text_x, text_y), font, font_scale, (255, 255, 255), text_thickness)

    if puddle_count > 0:
        print(f"检测到{puddle_count}个水坑，已框选标注")
    return frame, puddle_count, puddle_boxes

# --------------------------
# 3. 主循环（独立运行水坑检测）
# --------------------------
def main():
    # YOLO模型初始化（需确保模型路径正确）
    MODEL_PATH = "E:/AIglasses/rod_yolo26s_aug/weights/best.pt"  # 替换为你的模型路径
    try:
        model = YOLO(MODEL_PATH)
        print(f"YOLO模型加载成功：{MODEL_PATH}")
    except Exception as e:
        print(f"YOLO模型加载失败：{e}")
        return

    # 检测参数配置
    INFER_PARAMS = {
        "source": 0,  # 0=默认摄像头，1=外接摄像头
        "show": False,  # 关闭YOLO自带显示，使用自定义可视化
        "stream": True,  # 流式检测（逐帧处理）
        "conf": 0.3,  # 置信度阈值（过滤低置信度目标）
        "imgsz": 480,  # 输入图像尺寸（平衡速度与精度）
        "device": 0,  # 0=GPU，-1=CPU（无GPU时设为-1）
        "verbose": False  # 关闭冗余日志
    }

    print("水坑检测程序已启动，按'q'退出")
    try:
        # 启动YOLO流式检测
        for result in model.predict(**INFER_PARAMS):
            raw_frame = result.orig_img  # 获取原始帧

            # 步骤1：昏暗环境自动调亮
            bright_frame = adjust_brightness(raw_frame)

            # 步骤2：核心：水坑检测与可视化
            frame_with_puddle, puddle_count, _ = detect_and_mark_puddles(bright_frame, result)

            # 显示检测结果画面
            cv2.imshow("水面（水坑）反射识别专用窗口", frame_with_puddle)

            # 按Q退出
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("用户触发退出")
                break
    except Exception as e:
        print(f"主循环错误：{e}")
    finally:
        cv2.destroyAllWindows()
        print("水坑检测程序已停止，资源已释放")

if __name__ == "__main__":
    main()