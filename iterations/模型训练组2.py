from ultralytics import YOLO
import torch
import sys
import os
import time

# ===================== 基础配置 =====================
BASE_PATH = "E:/AIglasses"
DATA_YAML_PATH = r"E:\AIglasses\data\data.yaml"
TRAIN_SAVE_ROOT = "E:/AIglasses/yolov8-training"
CUSTOM_MODEL_CFG = r"E:\anaconda 3\envs\yolov8\Lib\site-packages\ultralytics\cfg\models\v8\yolov8-custom.yaml"

# ===================== 固定轮次配置 =====================
STAGE1_EPOCHS = 200  # 第一阶段：纯基础（空白）
STAGE2_EPOCHS = 400  # 第二阶段：加模块
STAGE3_EPOCHS = 400  # 第三阶段：纯基础（空白）

# ===================== 环境检查 =====================
print("📌 Python环境路径：", sys.executable)
print(f"📌 CUDA可用: {torch.cuda.is_available()}")
device_id = 0 if torch.cuda.is_available() else "cpu"
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True
    print(f"📌 使用GPU: {torch.cuda.get_device_name(device_id)}")

# ===================== 工具函数 =====================
def wait_for_file(file_path, timeout=300, interval=5):
    start_time = time.time()
    while not os.path.exists(file_path):
        if time.time() - start_time > timeout:
            print(f"❌ 超时：{file_path}生成失败")
            return False
        time.sleep(interval)
        print(f"⏳ 等待模型生成...")
    return True

def disable_all_modules(cfg_path):
    with open(cfg_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    new_lines = []
    for line in lines:
        if line.strip().startswith("custom:"):
            new_lines.append(line)
            new_lines.append("  attention: False\n")
            new_lines.append("  hungarian_matching: False\n")
        elif line.strip().startswith(("attn_", "hungarian_")):
            continue
        else:
            new_lines.append(line)
    with open(cfg_path, "w", encoding="utf-8") as f:
        f.writelines(new_lines)
    print("✅ 已彻底关闭所有自定义模块")

def enable_soft_modules(cfg_path):
    with open(cfg_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    new_lines = []
    for line in lines:
        if line.strip().startswith("custom:"):
            new_lines.append(line)
            new_lines.append("  attention: True\n")
            new_lines.append("  attn_weight: 0.3\n")
            new_lines.append("  attn_fusion_ratio: 0.3\n")
            new_lines.append("  attn_dropout: 0.05\n")
            new_lines.append("  hungarian_matching: True\n")
            new_lines.append("  hungarian_loss_weight: 0.3\n")
            new_lines.append("  hungarian_topk: 8\n")
            new_lines.append("  hungarian_iou: 0.25\n")
        elif line.strip().startswith(("attn_", "hungarian_")):
            continue
        else:
            new_lines.append(line)
    with open(cfg_path, "w", encoding="utf-8") as f:
        f.writelines(new_lines)
    print("✅ 已开启温和版模块（配置写入yaml）")

# ===================== 阶段1：200轮纯基础训练（空白，无模块） =====================
print("\n========== 阶段1：200轮纯基础训练（无模块） ==========")
disable_all_modules(CUSTOM_MODEL_CFG)
model_stage1 = YOLO(CUSTOM_MODEL_CFG)  # 加载纯基础模型
model_stage1.train(
    data=DATA_YAML_PATH,
    workers=0,
    epochs=STAGE1_EPOCHS,
    batch=12,
    imgsz=640,
    device=device_id,
    project=TRAIN_SAVE_ROOT,
    name="stage1_blank_200",
    lr0=0.00005,
    lrf=0.01,
    cos_lr=False,
    augment=False,
    mosaic=0.0,
    hsv_h=0.0,
    hsv_s=0.0,
    hsv_v=0.0,
    conf=0.0,
    iou=0.1,
    warmup_epochs=20,
    patience=0,
    verbose=True
)
stage1_best_path = os.path.join(TRAIN_SAVE_ROOT, "stage1_blank_200/weights/best.pt")
if not wait_for_file(stage1_best_path):
    print(f"❌ 阶段1模型失败：{stage1_best_path}")
    sys.exit(1)
print(f"✅ 阶段1完成：200轮纯基础训练，模型路径：{stage1_best_path}")

# ===================== 阶段2：400轮加模块训练 =====================
print("\n========== 阶段2：400轮加模块训练 ==========")
enable_soft_modules(CUSTOM_MODEL_CFG)
model_stage2 = YOLO(CUSTOM_MODEL_CFG)  # 加载带模块模型
model_stage2.load(stage1_best_path)     # 加载阶段1权重
model_stage2.train(
    data=DATA_YAML_PATH,
    workers=0,
    epochs=STAGE2_EPOCHS,
    batch=12,
    imgsz=640,
    device=device_id,
    project=TRAIN_SAVE_ROOT,
    name="stage2_module_400",
    lr0=0.00008,
    lrf=0.01,
    cos_lr=False,
    augment=False,
    conf=0.0,
    iou=0.1,
    warmup_epochs=10,
    patience=0,
    verbose=True
)
stage2_best_path = os.path.join(TRAIN_SAVE_ROOT, "stage2_module_400/weights/best.pt")
if not wait_for_file(stage2_best_path):
    print(f"❌ 阶段2模型失败：{stage2_best_path}")
    sys.exit(1)
print(f"✅ 阶段2完成：400轮模块训练，模型路径：{stage2_best_path}")

# ===================== 阶段3：400轮纯基础训练（空白，无模块） =====================
print("\n========== 阶段3：400轮纯基础训练（无模块） ==========")
disable_all_modules(CUSTOM_MODEL_CFG)
model_stage3 = YOLO(CUSTOM_MODEL_CFG)  # 加载纯基础模型
model_stage3.load(stage2_best_path)     # 加载阶段2权重
model_stage3.train(
    data=DATA_YAML_PATH,
    workers=0,
    epochs=STAGE3_EPOCHS,
    batch=12,
    imgsz=640,
    device=device_id,
    project=TRAIN_SAVE_ROOT,
    name="stage3_blank_400",
    lr0=0.00003,
    lrf=0.01,
    cos_lr=True,
    augment=True,
    mosaic=0.3,
    hsv_h=0.01,
    hsv_s=0.2,
    hsv_v=0.1,
    conf=0.001,
    iou=0.2,
    warmup_epochs=5,
    patience=0,
    verbose=True
)
stage3_best_path = os.path.join(TRAIN_SAVE_ROOT, "stage3_blank_400/weights/best.pt")
if not wait_for_file(stage3_best_path):
    print(f"❌ 阶段3模型失败：{stage3_best_path}")
    sys.exit(1)

# ===================== 训练完成总结 =====================
print("\n🎉 1000轮三段式训练全部完成！")
print(f"✅ 阶段1：200轮纯基础（空白）→ 打牢基础")
print(f"✅ 阶段2：400轮加模块 → 推动mAP攀升")
print(f"✅ 阶段3：400轮纯基础（空白）→ 稳精度收尾")
print(f"📁 最终模型路径：{stage3_best_path}")