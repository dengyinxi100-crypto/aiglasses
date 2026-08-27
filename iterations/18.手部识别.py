import cv2
import torch
import torch.nn as nn
import numpy as np
import mediapipe as mp  # 新增：手部检测库

# ====================== 手部检测初始化（MediaPipe）======================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,  # 视频模式（实时检测）
    max_num_hands=1,  # 最多检测1只手
    min_detection_confidence=0.5,  # 检测置信度阈值
    min_tracking_confidence=0.5  # 追踪置信度阈值
)
mp_drawing = mp.solutions.drawing_utils  # 绘制工具

# ====================== 3D CNN模型定义（高分辨率显存优化版）======================
class _3DCNN(nn.Module):
    def __init__(self, in_channels=1, num_classes=10, input_shape=(6, 120, 320)):  # 关键：时序6帧，手部裁剪后尺寸(120,320)
        """
        高分辨率适配版3D CNN：仅对裁剪后的手部区域处理，大幅省显存
        Args:
            input_shape: (时序长度T=6, 手部高度H=120, 手部宽度W=320)
        """
        super(_3DCNN, self).__init__()

        # 极致精简卷积块（仅2个卷积块，通道数最小化）
        self.conv_block1 = nn.Sequential(
            nn.Conv3d(in_channels, 8, kernel_size=(3, 3, 3), padding=1, stride=1),  # 通道数8（最小化）
            nn.BatchNorm3d(8),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(2, 3, 3), stride=(2, 3, 3))  # 增大空间下采样
        )

        self.conv_block2 = nn.Sequential(
            nn.Conv3d(8, 16, kernel_size=(3, 3, 3), padding=1, stride=1),  # 通道数16
            nn.BatchNorm3d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))
        )

        # 自动计算全连接层输入维度
        self.feature_dim = self._calculate_feature_dim(input_shape)

        # 超精简全连接层
        self.fc_block = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.feature_dim, 128),  # 仅128个神经元
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)  # 直接输出类别
        )

    def _calculate_feature_dim(self, input_shape):
        dummy_input = torch.randn(1, 1, *input_shape)  # (batch, channel, T, H, W)
        x = self.conv_block1(dummy_input)
        x = self.conv_block2(x)
        return x.numel()

    def forward(self, x):
        """前向传播：输入形状 (batch, 1, 6, 120, 320)"""
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = self.fc_block(x)
        return x

# ====================== 辅助函数：手部检测与裁剪 ======================
def detect_and_crop_hand(frame, hands_model, padding=20):
    """
    检测手部并裁剪手部区域（返回裁剪后的灰度图+手部框坐标）
    Args:
        frame: 原始BGR帧（1280×480）
        hands_model: MediaPipe手部检测模型
        padding: 手部框额外padding（避免裁剪到手指）
    Returns:
        cropped_gray: 裁剪后的手部灰度图（120×320）
        hand_box: 手部框坐标 (x1, y1, x2, y2)（无手时为None）
    """
    h, w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # MediaPipe需要RGB输入
    results = hands_model.process(rgb_frame)

    hand_box = None
    cropped_gray = np.zeros((120, 320), dtype=np.float32)  # 默认空图

    if results.multi_hand_landmarks:
        # 获取手部关键点的边界框
        landmarks = results.multi_hand_landmarks[0].landmark
        x_coords = [lm.x * w for lm in landmarks]
        y_coords = [lm.y * h for lm in landmarks]

        # 计算边界框（加padding，避免超出画面）
        x1 = max(0, int(min(x_coords) - padding))
        y1 = max(0, int(min(y_coords) - padding))
        x2 = min(w, int(max(x_coords) + padding))
        y2 = min(h, int(max(y_coords) + padding))
        hand_box = (x1, y1, x2, y2)

        # 裁剪手部区域并缩放为固定尺寸(120×320)
        cropped_frame = frame[y1:y2, x1:x2]
        cropped_gray = cv2.cvtColor(cropped_frame, cv2.COLOR_BGR2GRAY)
        cropped_gray = cv2.resize(cropped_gray, (320, 120))  # (W, H) → 匹配模型输入

    return cropped_gray, hand_box

# ====================== 摄像头采集+推理+手部检测 =======================
def main():
    # ---------------------- 配置参数（1280×480高分辨率）----------------------
    CAMERA_INDEX = 1  # 外接摄像头
    TARGET_FRAMES = 6  # 时序长度6帧（进一步省显存）
    INPUT_RESOLUTION = (1280, 480)  # 保持1280×480高分辨率
    HAND_CROP_SIZE = (320, 120)  # 裁剪后的手部尺寸（W×H）
    NUM_CLASSES = 10  # 分类类别数
    USE_GPU = torch.cuda.is_available()

    # ---------------------- 初始化模型（适配手部裁剪尺寸）----------------------
    model = _3DCNN(
        in_channels=1,
        num_classes=NUM_CLASSES,
        input_shape=(TARGET_FRAMES, HAND_CROP_SIZE[1], HAND_CROP_SIZE[0])  # (T, H, W)
    )
    model.eval()
    device = torch.device("cuda" if USE_GPU else "cpu")
    model.to(device)
    print(f"模型加载完成，运行设备：{device}")
    print(f"全连接层输入维度：{model.feature_dim}")
    print(f"显存占用预估：≈200-300 MiB（1280×480分辨率）")

    # ---------------------- 初始化摄像头（1280×480）----------------------
    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, INPUT_RESOLUTION[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, INPUT_RESOLUTION[1])
    cap.set(cv2.CAP_PROP_FPS, 30)

    if not cap.isOpened():
        print(f"错误：无法打开摄像头（索引{CAMERA_INDEX}）！")
        return

    # 验证实际分辨率
    actual_w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    actual_h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    if (actual_w, actual_h) != INPUT_RESOLUTION:
        print(f"警告：摄像头实际分辨率：({actual_w:.0f}, {actual_h:.0f})（已自动适配）")
        INPUT_RESOLUTION = (int(actual_w), int(actual_h))

    # ---------------------- 采集+手部检测+推理循环 ----------------------
    frame_sequence = []  # 存储裁剪后的手部帧序列
    print("\n开始采集画面，按'q'退出...")

    with torch.no_grad():
        while True:
            ret, frame = cap.read()
            if not ret:
                print("错误：无法读取摄像头画面！")
                break

            # 1. 手部检测+裁剪（核心：仅处理手部区域，省显存）
            cropped_gray, hand_box = detect_and_crop_hand(frame, hands)
            normalized = cropped_gray / 255.0  # 归一化
            normalized = np.float32(normalized)

            # 2. 绘制手部框和关键点（实时显示）
            if hand_box is not None:
                x1, y1, x2, y2 = hand_box
                # 绘制手部边界框（绿色）
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
                # 绘制手部关键点（MediaPipe自带绘制）
                results = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                if results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        frame,
                        results.multi_hand_landmarks[0],
                        mp_hands.HAND_CONNECTIONS,
                        mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=3),
                        mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2)
                    )
            else:
                # 无手时显示提示
                cv2.putText(
                    frame,
                    "No Hand Detected!",
                    (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2,
                    (0, 0, 255),
                    3
                )

            # 3. 收集手部帧序列（仅当检测到手时才收集）
            if hand_box is not None:
                frame_sequence.append(normalized)
                if len(frame_sequence) > TARGET_FRAMES:
                    frame_sequence.pop(0)

            # 4. 帧序列满足长度时推理
            if len(frame_sequence) == TARGET_FRAMES:
                # 转换为张量：(T, H, W) → (1, 1, T, H, W)
                input_tensor = torch.from_numpy(np.array(frame_sequence))
                input_tensor = input_tensor.unsqueeze(0).unsqueeze(0)
                input_tensor = input_tensor.to(device)

                # 推理
                output = model(input_tensor)
                pred_class = torch.argmax(output, dim=1).item()
                pred_prob = torch.softmax(output, dim=1)[0][pred_class].item()

                # 显示预测结果（蓝色文字）
                cv2.putText(
                    frame,
                    f"Hand Gesture: {pred_class} | Prob: {pred_prob:.2f}",
                    (50, 120),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2,
                    (255, 0, 0),
                    3
                )

            # 5. 显示高分辨率画面（1280×480）
            cv2.imshow("3D CNN Hand Gesture Recognition (1280x480)", frame)

            # 6. 按'q'退出
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("收到退出指令，释放资源...")
                break

    # ---------------------- 释放资源 ----------------------
    cap.release()
    cv2.destroyAllWindows()
    hands.close()  # 关闭MediaPipe手部检测
    print("程序已退出！")

if __name__ == "__main__":
    main()