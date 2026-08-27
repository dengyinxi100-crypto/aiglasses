from ultralytics import YOLO
import torch
import sys
import os
import time

# ===================== 核心超参数配置（导盲设备最优值） =====================
# 基础路径配置（和组2完全一致）
BASE_PATH = "E:/AIglasses"
MODEL_PRETRAINED = r"E:\AIglasses\model\yolo11s.pt"
DATA_YAML_PATH = os.path.join(BASE_PATH, "data/data.yaml")
TRAIN_SAVE_ROOT = "E:/AIglasses/yolov8-training"
# 自定义模型配置文件路径（和组2一致，确保可运行）
CUSTOM_MODEL_CFG = r"E:\anaconda 3\envs\yolov8\Lib\site-packages\ultralytics\cfg\models\v8\yolov8-custom.yaml"

# 模块权重配置（导盲设备场景最优值）
ATTN_WEIGHT = 0.8  # 注意力机制权重
HUNGARIAN_LOSS_WEIGHT = 1.2  # 匈牙利匹配损失权重
CONF_WEIGHT = 1.5  # 置信度损失权重（提升小目标检测置信度）
DETECT_WEIGHT = 1.3  # 识别/检测损失权重（强化障碍物识别）
TIME_FRAME_WINDOW = 5  # 时间帧窗口（融合多帧特征）


# ===================== 工具函数：更新自定义模型配置文件 =====================
def update_custom_cfg(cfg_path, stage_params):
    """
    分阶段更新模型配置文件的自定义参数
    :param cfg_path: 自定义模型配置文件路径
    :param stage_params: 该阶段的参数字典（如attention、hungarian_matching等）
    """
    # 读取原有配置
    if not os.path.exists(cfg_path):
        print(f"❌ 自定义配置文件不存在：{cfg_path}")
        sys.exit(1)

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg_lines = f.readlines()

    # 重构custom块
    new_lines = []
    in_custom_block = False
    for line in cfg_lines:
        if line.strip().startswith("custom:"):
            in_custom_block = True
            new_lines.append(line)
            # 写入当前阶段的所有参数
            for k, v in stage_params.items():
                new_lines.append(f"  {k}: {v}\n")
        elif in_custom_block and line.strip().startswith(
                ("attention", "attn_", "hungarian_", "conf_", "detect_", "time_frame_")
        ):
            # 跳过旧参数行
            continue
        elif in_custom_block and (line.strip() == "" or not line.startswith("  ")):
            # 退出custom块
            in_custom_block = False
            new_lines.append(line)
        else:
            new_lines.append(line)

    # 保存更新后的配置
    with open(cfg_path, "w", encoding="utf-8") as f:
        f.writelines(new_lines)
    print(f"✅ 已更新阶段参数：{list(stage_params.keys())[:3]}...")


# ===================== 环境检查（和组2完全一致） =====================
print("Python 路径:", sys.executable)
print("CUDA 可用:", torch.cuda.is_available())
device_id = 0 if torch.cuda.is_available() else "cpu"
if torch.cuda.is_available():
    print(f"使用GPU: {torch.cuda.get_device_name(device_id)}")
    torch.backends.cudnn.benchmark = True  # 加速CUDA推理


# ===================== 工具函数：智能等待文件生成（保留组3逻辑） =====================
def wait_for_file(file_path, timeout=300, interval=5):
    """等待文件生成，超时返回False"""
    start_time = time.time()
    while not os.path.exists(file_path):
        if time.time() - start_time > timeout:
            print(f"❌ 超时：等待{file_path}超过{timeout}秒")
            return False
        time.sleep(interval)
        print(f"⏳ 等待文件生成中... 已等待{int(time.time() - start_time)}秒")
    return True


# ===================== 阶段1：400轮 仅开启注意力+匈牙利匹配 =====================
print("\n===== 组3 阶段1：400轮 注意力+匈牙利匹配 =====")
# 阶段1参数配置
stage1_params = {
    "attention": True,
    "attn_weight": ATTN_WEIGHT,
    "hungarian_matching": True,
    "hungarian_loss_weight": HUNGARIAN_LOSS_WEIGHT,
    "conf_weight": CONF_WEIGHT,  # 提前配置，阶段2直接生效
    "detect_weight": DETECT_WEIGHT,
    "time_frame_window": TIME_FRAME_WINDOW,
    "time_frame_fusion": False  # 阶段1关闭时间帧融合
}
# 更新配置文件
update_custom_cfg(CUSTOM_MODEL_CFG, stage1_params)

# 加载模型（先加载自定义配置，再加载预训练权重）
model1 = YOLO(CUSTOM_MODEL_CFG)
model1 = model1.load(MODEL_PRETRAINED)

# 阶段1训练（仅传YOLO原生参数，自定义参数在配置文件中）
model1.train(
    data=DATA_YAML_PATH,
    workers=0,
    epochs=400,
    cache=False,
    batch=6,
    imgsz=640,
    device=device_id,
    project=TRAIN_SAVE_ROOT,
    name="folder3_stage1",  # 保留组3命名
    resume=False,
    augment=True,
    lr0=0.001,
    cos_lr=True,
    patience=0,
    save=True,
    verbose=True
    # ❌ 移除所有自定义参数，避免校验报错
)

# 导出阶段1模型（保留组3逻辑）
p1_path = os.path.join(TRAIN_SAVE_ROOT, "folder3_stage1/weights/best.pt")
if wait_for_file(p1_path):
    m1 = YOLO(p1_path)
    onnx_path1 = m1.export(format="onnx", imgsz=640)
    print(f"✅ 阶段1 ONNX导出完成：{onnx_path1}")
else:
    print("❌ 阶段1模型文件未找到，终止训练")
    sys.exit(1)

# ===================== 阶段2：300轮 全模块开启（新增置信度/时间帧/识别权重） =====================
print("\n===== 组3 阶段2：300轮 全模块开启 =====")
# 阶段2参数配置（开启所有模块）
stage2_params = {
    "attention": True,
    "attn_weight": ATTN_WEIGHT,
    "hungarian_matching": True,
    "hungarian_loss_weight": HUNGARIAN_LOSS_WEIGHT,
    "conf_weight": CONF_WEIGHT,
    "detect_weight": DETECT_WEIGHT,
    "time_frame_window": TIME_FRAME_WINDOW,
    "time_frame_fusion": True  # 开启时间帧融合
}
# 更新配置文件
update_custom_cfg(CUSTOM_MODEL_CFG, stage2_params)

# 加载阶段1模型
model2 = YOLO(p1_path)
# 阶段2训练（仅传原生参数）
model2.train(
    data=DATA_YAML_PATH,
    workers=0,
    epochs=300,
    cache=False,
    batch=6,
    imgsz=640,
    device=device_id,
    project=TRAIN_SAVE_ROOT,
    name="folder3_stage2",  # 保留组3命名
    resume=False,
    augment=True,
    lr0=0.001,
    cos_lr=True,
    patience=0,
    save=True,
    verbose=True
)

# 导出阶段2模型（保留组3逻辑）
p2_path = os.path.join(TRAIN_SAVE_ROOT, "folder3_stage2/weights/best.pt")
if wait_for_file(p2_path):
    m2 = YOLO(p2_path)
    onnx_path2 = m2.export(format="onnx", imgsz=640)
    print(f"✅ 阶段2 ONNX导出完成：{onnx_path2}")
else:
    print("❌ 阶段2模型文件未找到，终止训练")
    sys.exit(1)

# ===================== 阶段3：300轮 关闭所有额外模块 =====================
print("\n===== 组3 阶段3：300轮 关闭所有模块（空白训练） =====")
# 阶段3参数配置（关闭所有自定义模块）
stage3_params = {
    "attention": False,
    "hungarian_matching": False,
    "time_frame_fusion": False
}
# 更新配置文件
update_custom_cfg(CUSTOM_MODEL_CFG, stage3_params)

# 加载阶段2模型
model3 = YOLO(p2_path)
# 阶段3训练（仅传原生参数）
model3.train(
    data=DATA_YAML_PATH,
    workers=0,
    epochs=300,
    cache=False,
    batch=6,
    imgsz=640,
    device=device_id,
    project=TRAIN_SAVE_ROOT,
    name="folder31",  # 保留组3命名
    resume=False,
    augment=True,
    lr0=0.001,
    cos_lr=True,
    patience=0,
    save=True,
    verbose=True
)

# 导出最终模型（保留组3逻辑）
p3_path = os.path.join(TRAIN_SAVE_ROOT, "folder31/weights/best.pt")
if wait_for_file(p3_path):
    m3 = YOLO(p3_path)
    onnx_path3 = m3.export(format="onnx", imgsz=640)
    print(f"✅ 最终模型 ONNX导出完成：{onnx_path3}")
    print("\n🎉 组3 全部训练阶段完成！")
else:
    print("❌ 最终模型文件未找到")