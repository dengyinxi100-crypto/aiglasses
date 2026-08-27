import torch
import torchvision

print("PyTorch 版本:", torch.__version__)
print("Torchvision 版本:", torchvision.__version__)
print(f"CUDA 可用: {torch.cuda.is_available()}")  # 应输出 True
print(f"GPU 名称: {torch.cuda.get_device_name(0)}")  # 应输出 RTX 4060
print(f"当前显存使用: {torch.cuda.memory_allocated(0)/1024**2:.2f} MB")  # 应显示较低的初始占用
print("CUDA 可用:", torch.cuda.is_available())
# 测试 NMS 是否支持 CUDA
try:
    boxes = torch.tensor([[10., 10., 20., 20.]], device="cuda")
    scores = torch.tensor([0.9], device="cuda")
    torchvision.ops.nms(boxes, scores, 0.5)
    print("✅ NMS 支持 CUDA")
except Exception as e:
    print("❌ NMS 不支持 CUDA:", e)