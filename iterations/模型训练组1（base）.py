from ultralytics import YOLO
import torch
import sys
import os

# ===================== 基础配置（改用组2的可运行路径写法） =====================
BASE_PATH = "E:/AIglasses"
# 关键：加r前缀（原始字符串），和组2一致，避免Windows路径转义
MODEL_PRETRAINED = r"E:\AIglasses\model\yolo11s.pt"
# 沿用组2的路径拼接逻辑（组2能跑，这个写法兼容）
DATA_YAML_PATH = os.path.join(BASE_PATH, "data/data.yaml")
# 固定训练结果保存根路径（和组2一致）
TRAIN_SAVE_ROOT = "E:/AIglasses/yolov8-training"

# ===================== 环境检查（和组2一致，加CUDA优化更稳定） =====================
print("当前Python环境路径：", sys.executable)
print(f"CUDA 可用: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    device_id = 0
    print(f"当前设备: {torch.cuda.get_device_name(device_id)}")
    # 组2里的CUDA优化，加上更稳定
    torch.backends.cudnn.benchmark = True
else:
    device_id = "cpu"
    print("未检测到可用GPU，将使用CPU")

# ===================== 模型加载与训练（保留组1的核心逻辑） =====================
model = YOLO(MODEL_PRETRAINED)

results = model.train(
    data=DATA_YAML_PATH,
    workers=0,
    epochs=1000,  # 保留组1的1000轮训练
    cache=False,
    batch=6,
    imgsz=640,
    device=device_id,
    project=TRAIN_SAVE_ROOT,
    name="base",  # 保留组1的base文件夹命名
    resume=False,
    augment=True,
    lr0=0.001,
    cos_lr=True,
    patience=0,
    save=True,
    verbose=True,
)

# ===================== 模型导出（保留组1逻辑，路径写法和组2一致） =====================
trained_model_path = os.path.join(TRAIN_SAVE_ROOT, "base/weights/best.pt")
if os.path.exists(trained_model_path):
    trained_model = YOLO(trained_model_path)
    onnx_path = trained_model.export(format="onnx", imgsz=640)
    print("base组 ONNX 导出完成，路径：", onnx_path)
else:
    print(f"base组未找到训练好的模型，请检查路径：{trained_model_path}")