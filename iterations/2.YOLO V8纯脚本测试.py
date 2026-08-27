from ultralytics import YOLO

#只加载模型测试
model = YOLO("E:/AIglasses/rod_yolo26s_aug/weights/best.pt")  #yolov8n可以替换成其他yolo模型
print("YOLO模型所有类别：", model.names)
print("模型加载成功！")
# 在模型初始化后添加：
