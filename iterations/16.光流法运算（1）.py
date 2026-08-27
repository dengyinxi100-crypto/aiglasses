import cv2
import numpy as np

# LK光流参数配置
lk_params = dict(
    winSize=(15, 15),
    maxLevel=2,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
)

# FAST角点检测器配置
fast = cv2.FastFeatureDetector_create(
    threshold=20,  # 角点响应阈值
    nonmaxSuppression=True  # 启用非极大值抑制
)

# 跟踪参数
track_len = 10  # 每条轨迹的最大长度
detect_interval = 5  # 角点检测间隔（每n帧检测一次）
tracks = []  # 存储跟踪轨迹
frame_idx = 0  # 帧计数器
prev_gray = None  # 上一帧灰度图

# 打开摄像头（0为默认摄像头，1为外接摄像头）
cap = cv2.VideoCapture(0)

# 检查摄像头是否成功打开
if not cap.isOpened():
    print("无法打开摄像头")
    exit()

while True:
    # 读取摄像头帧
    ret, frame = cap.read()
    if not ret:
        print("无法获取帧")
        break

    # 转换为灰度图
    frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    vis = frame.copy()  # 用于可视化的图像副本
    h, w = frame_gray.shape  # 获取图像尺寸

    # 光流跟踪逻辑
    if len(tracks) > 0 and prev_gray is not None:
        img0, img1 = prev_gray, frame_gray
        p0 = np.float32([tr[-1] for tr in tracks]).reshape(-1, 1, 2)

        # 角点筛选：保留稀疏分布的角点（基于欧氏距离）
        value_x = []
        if len(p0) > 0:
            keep = []
            for i in range(len(p0)):
                x1, y1 = p0[i][0]
                # 检查是否与已保留的角点距离过近
                too_close = False
                for j in keep:
                    x2, y2 = p0[j][0]
                    dist = np.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)
                    if dist < 10:  # 最小距离阈值
                        too_close = True
                        break
                if not too_close:
                    keep.append(i)
            value_x = [p0[i] for i in keep]

        # 计算动态阈值（基于反向光流验证）
        good_threshold = 1.0  # 默认固定阈值
        if len(value_x) > 0:
            new_value_x = np.float32([tr[-1] for tr in value_x]).reshape(-1, 1, 2)
            new_p1, st, err = cv2.calcOpticalFlowPyrLK(img0, img1, new_value_x, None, **lk_params)
            new_p0r, st, err = cv2.calcOpticalFlowPyrLK(img1, img0, new_p1, None, **lk_params)
            new_d = abs(new_value_x - new_p0r).reshape(-1, 2).max(-1)
            mean = np.mean(new_d) if len(new_d) > 0 else 1.0
            good_threshold = 0.5 * mean

        # 执行光流跟踪并验证
        p1, st, err = cv2.calcOpticalFlowPyrLK(img0, img1, p0, None, **lk_params)
        p0r, st, err = cv2.calcOpticalFlowPyrLK(img1, img0, p1, None, **lk_params)
        d = abs(p0 - p0r).reshape(-1, 2).max(-1)
        good = d <= good_threshold

        # 更新有效轨迹
        new_tracks = []
        for tr, (x, y), good_flag in zip(tracks, p1.reshape(-1, 2), good):
            if not good_flag:
                continue
            # 边界检查：过滤超出图像范围的点
            if 0 <= x < w and 0 <= y < h:
                tr.append((x, y))
                if len(tr) > track_len:
                    del tr[0]  # 保持轨迹长度
                new_tracks.append(tr)
                cv2.circle(vis, (int(x), int(y)), 2, (0, 255, 0), -1)  # 绘制当前角点
        tracks = new_tracks

        # 绘制轨迹线
        cv2.polylines(vis, [np.int32(tr) for tr in tracks], False, (0, 255, 0), 1)

    # 定期检测新角点（每detect_interval帧）
    if frame_idx % detect_interval == 0:
        # 检测角点
        corners = fast.detect(frame_gray, None)
        if corners is not None:
            # 过滤边缘附近的角点（避免跟踪出界）
            valid_corners = []
            for corner in corners:
                x, y = corner.pt
                # 确保角点距离图像边缘有一定距离（10像素）
                if 10 < x < (w - 10) and 10 < y < (h - 10):
                    valid_corners.append(corner)
            # 添加新角点到跟踪列表
            for corner in valid_corners:
                tracks.append([(corner.pt[0], corner.pt[1])])

    # 更新帧计数器和上一帧灰度图
    frame_idx += 1
    prev_gray = frame_gray.copy()

    # 显示结果
    cv2.imshow('LK Optical Flow Tracking (Camera)', vis)

    # 按ESC退出
    ch = 0xFF & cv2.waitKey(1)
    if ch == 27:
        break

# 释放资源
cap.release()
cv2.destroyAllWindows()