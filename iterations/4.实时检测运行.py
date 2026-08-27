from ultralytics import YOLO
import cv2  # 导入OpenCV处理窗口

# 加载yolov8s模型（替换为模型路径）
model = YOLO("E:/AIglasses/rod_yolo26s_aug/weights/best.pt")  # 替换为你实际的绝对路径，核心修改：可从yolov8n.pt改为其他yolo模型

# 实时检测：根据实际摄像头索引调整（0为内置，1为外接等）
results = model.predict(
    source=0,  # 摄像头索引（根据检测结果修改）
    show=True,  # 显示实时窗口
    stream=True,  # 流式处理提升实时性
    conf=0.5  # 置信度阈值（根据需求调整）
)

# 循环处理每一帧，维持窗口显示
for result in results:
    # 可选：解析检测结果（如类别、坐标等）
    boxes = result.boxes  # 获取检测框信息
    for box in boxes:
        cls = box.cls  # 类别索引
        conf = box.conf  # 置信度
        xyxy = box.xyxy  # 坐标（左上角x,y，右下角x,y）
        print(f"检测到：{model.names[int(cls)]}，置信度：{conf.item():.2f}，坐标：{xyxy.tolist()}")

    # 监听Q键退出
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 释放资源
cv2.destroyAllWindows()
print("实时检测已退出")
