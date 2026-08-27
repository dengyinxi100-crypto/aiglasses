import torch
infer_params = {
    # ... 其他参数 ...
    "device": 0  # 重新启用 GPU
}
print("PyTorch 版本:", torch.__version__)
print("CUDA 支持:", torch.cuda.is_available())  # 应返回 True
print("CUDA 版本:", torch.version.cuda)         # 应显示你的 CUDA 版本（如 12.1）
print("GPU 数量:", torch.cuda.device_count())   # 应 ≥1