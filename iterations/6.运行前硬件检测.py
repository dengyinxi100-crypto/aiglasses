import cv2

# 打开摄像头（索引0）
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ 摄像头无法打开！检查索引或设备连接")
    exit()

# 显示窗口（无YOLO，纯OpenCV测试）
while True:
    ret, frame = cap.read()  # 读取一帧
    if not ret:
        print("❌ 无法获取画面，摄像头可能被占用")
        break

    cv2.imshow("Test Camera", frame)  # 显示原始画面

    # 必须加！按Q退出
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()