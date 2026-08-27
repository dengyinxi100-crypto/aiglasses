from ultralytics import YOLO
import torch
import sys
import os
import time

# ===================== 工业级超参数配置（业内最优值） =====================
# 基础路径（和组2完全一致）
BASE_PATH = "E:/AIglasses"
MODEL_PRETRAINED = r"E:\AIglasses\model\yolo11s.pt"
DATA_YAML_PATH = os.path.join(BASE_PATH, "data/data.yaml")
TRAIN_SAVE_ROOT = "E:/AIglasses/yolov8-training"
# 自定义模型配置文件路径（复用组2/3的可运行配置文件）
CUSTOM_MODEL_CFG = r"E:\anaconda 3\envs\yolov8\Lib\site-packages\ultralytics\cfg\models\v8\yolov8-custom.yaml"

# 模块权重（导盲设备场景业内最优值）
## 基础模块
ATTN_WEIGHT = 0.85  # 注意力权重（YOLO11官方推荐0.8-0.9）
HUNGARIAN_LOSS_WEIGHT = 1.3  # 匈牙利匹配权重（小目标最优1.2-1.4）
## 阶段2新增模块
CONF_WEIGHT = 1.6  # 置信度权重（提升障碍物检测稳定性）
DETECT_WEIGHT = 1.4  # 识别权重（强化分类精度）
TIME_FRAME_WINDOW = 6  # 时间帧窗口（多帧融合最优值）
## 阶段3平滑模块
BOX_SMOOTH_WEIGHT = 0.9  # 框平滑权重（业内最优0.8-1.0）
SMOOTH_L1_LOSS = True  # 开启Smooth L1损失（替代普通L1，提升框回归稳定性）
GRAD_ACCUMULATE = 2  # 梯度累积（小批次等效大批次）


# ===================== 核心工具函数：分阶段更新自定义配置文件 =====================
def update_custom_cfg(cfg_path, stage_params):
    """
    工业级配置更新：分阶段写入自定义参数到模型配置文件
    :param cfg_path: 自定义模型配置文件路径
    :param stage_params: 该阶段的参数字典
    """
    if not os.path.exists(cfg_path):
        print(f"❌ 自定义配置文件不存在：{cfg_path}")
        sys.exit(1)

    # 读取原有配置
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg_lines = f.readlines()

    # 重构custom块（保留格式，更新参数）
    new_lines = []
    in_custom_block = False
    for line in cfg_lines:
        if line.strip().startswith("custom:"):
            in_custom_block = True
            new_lines.append(line)
            # 写入当前阶段所有参数（按顺序排版，工业级规范）
            for k, v in sorted(stage_params.items()):
                new_lines.append(f"  {k}: {v}\n")
        elif in_custom_block and line.strip().startswith(
                ("attention", "attn_", "hungarian_", "conf_", "detect_", "time_frame_", "box_", "smooth_")
        ):
            # 跳过旧参数行，避免重复
            continue
        elif in_custom_block and (line.strip() == "" or not line.startswith("  ")):
            # 退出custom块
            in_custom_block = False
            new_lines.append(line)
        else:
            new_lines.append(line)

    # 保存更新后的配置（工业级编码格式）
    with open(cfg_path, "w", encoding="utf-8") as f:
        f.writelines(new_lines)
    print(f"✅ 阶段参数更新完成：共{len(stage_params)}个参数")


# ===================== 环境检查（工业级配置，修正混合精度写法） =====================
print("Python 路径:", sys.executable)
print("CUDA 可用:", torch.cuda.is_available())
device_id = 0 if torch.cuda.is_available() else "cpu"
if torch.cuda.is_available():
    print(f"使用GPU: {torch.cuda.get_device_name(device_id)}")
    torch.backends.cudnn.benchmark = True  # CUDA速度优先
    torch.backends.cudnn.deterministic = False  # 关闭确定性，提升速度
    # 混合精度训练通过YOLO原生amp=True实现，无需手动开启autocast


# ===================== 智能文件等待函数（工业级鲁棒性） =====================
def wait_for_file(file_path, timeout=300, interval=5):
    """等待文件生成，超时返回False（工业级鲁棒性）"""
    start_time = time.time()
    while not os.path.exists(file_path):
        if time.time() - start_time > timeout:
            print(f"❌ 超时：等待{file_path}超过{timeout}秒")
            return False
        time.sleep(interval)
        print(f"⏳ 等待文件生成中... 已等待{int(time.time() - start_time)}秒")
    return True


# ===================== 阶段1：400轮 仅注意力+匈牙利匹配 =====================
print("\n===== 组4 阶段1：400轮 注意力+匈牙利匹配（业内最优权重） =====")
# 阶段1参数配置（仅开启核心模块）
stage1_params = {
    "attention": True,
    "attn_weight": ATTN_WEIGHT,
    "hungarian_matching": True,
    "hungarian_loss_weight": HUNGARIAN_LOSS_WEIGHT,
    # 提前配置通用参数，阶段2直接生效
    "conf_weight": CONF_WEIGHT,
    "detect_weight": DETECT_WEIGHT,
    "time_frame_window": TIME_FRAME_WINDOW,
    "time_frame_fusion": False,
    "box_smooth_weight": BOX_SMOOTH_WEIGHT,
    "smooth_l1_loss": SMOOTH_L1_LOSS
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
    name="folder4_stage1",  # 独立命名避免覆盖
    resume=False,
    augment=True,
    lr0=0.001,
    cos_lr=True,
    patience=0,
    save=True,
    verbose=True,
    # 工业级训练优化（YOLO原生支持，保留）
    grad_accumulate=GRAD_ACCUMULATE,
    amp=True  # 混合精度训练
)

# 导出阶段1模型（工业级部署优化）
p1_path = os.path.join(TRAIN_SAVE_ROOT, "folder4_stage1/weights/best.pt")
if wait_for_file(p1_path):
    m1 = YOLO(p1_path)
    onnx_path1 = m1.export(format="onnx", imgsz=640, simplify=True)  # ONNX简化
    print(f"✅ 阶段1 ONNX导出完成：{onnx_path1}")
else:
    print("❌ 阶段1模型文件未找到，终止训练")
    sys.exit(1)

# ===================== 阶段2：300轮 全模块开启 =====================
print("\n===== 组4 阶段2：300轮 全模块（置信度+时间帧+识别权重+注意力+匈牙利） =====")
# 阶段2参数配置（开启全模块）
stage2_params = {
    "attention": True,
    "attn_weight": ATTN_WEIGHT,
    "hungarian_matching": True,
    "hungarian_loss_weight": HUNGARIAN_LOSS_WEIGHT,
    "conf_weight": CONF_WEIGHT,
    "detect_weight": DETECT_WEIGHT,
    "time_frame_window": TIME_FRAME_WINDOW,
    "time_frame_fusion": True,  # 开启时间帧融合
    "box_smooth_weight": BOX_SMOOTH_WEIGHT,
    "smooth_l1_loss": SMOOTH_L1_LOSS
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
    name="folder4_stage2",  # 独立命名
    resume=False,
    augment=True,
    lr0=0.001,
    cos_lr=True,
    patience=0,
    save=True,
    verbose=True,
    # 工业级训练优化
    grad_accumulate=GRAD_ACCUMULATE,
    amp=True
)

# 导出阶段2模型
p2_path = os.path.join(TRAIN_SAVE_ROOT, "folder4_stage2/weights/best.pt")
if wait_for_file(p2_path):
    m2 = YOLO(p2_path)
    onnx_path2 = m2.export(format="onnx", imgsz=640, simplify=True)
    print(f"✅ 阶段2 ONNX导出完成：{onnx_path2}")
else:
    print("❌ 阶段2模型文件未找到，终止训练")
    sys.exit(1)

# ===================== 阶段3：300轮 仅匈牙利+平滑度模块（关闭所有冗余） =====================
print("\n===== 组4 阶段3：300轮 仅匈牙利+平滑度模块 =====")
# 阶段3参数配置（仅保留核心平滑模块）
stage3_params = {
    "attention": False,  # 关闭注意力
    "time_frame_fusion": False,  # 关闭时间帧
    "hungarian_matching": True,  # 仅保留匈牙利匹配
    "hungarian_loss_weight": HUNGARIAN_LOSS_WEIGHT,
    "box_smooth_weight": BOX_SMOOTH_WEIGHT,  # 框平滑
    "smooth_l1_loss": SMOOTH_L1_LOSS  # Smooth L1损失
}
# 更新配置文件
update_custom_cfg(CUSTOM_MODEL_CFG, stage3_params)

# 加载阶段2模型
model3 = YOLO(p2_path)
# 阶段3训练（仅传原生参数，降低学习率）
model3.train(
    data=DATA_YAML_PATH,
    workers=0,
    epochs=300,
    cache=False,
    batch=6,
    imgsz=640,
    device=device_id,
    project=TRAIN_SAVE_ROOT,
    name="folder4_final",  # 最终模型命名
    resume=False,
    augment=True,
    lr0=0.0008,  # 阶段3降低学习率（业内常规操作）
    cos_lr=True,
    patience=0,
    save=True,
    verbose=True,
    # 工业级训练优化
    grad_accumulate=GRAD_ACCUMULATE,
    amp=True
)

# 导出最终模型（工业级部署深度优化）
p3_path = os.path.join(TRAIN_SAVE_ROOT, "folder4_final/weights/best.pt")
if wait_for_file(p3_path):
    m3 = YOLO(p3_path)
    onnx_path3 = m3.export(
        format="onnx",
        imgsz=640,
        simplify=True,  # ONNX简化（工业级部署必备）
        opset=12,  # 兼容TensorRT/OpenVINO等部署框架
        dynamic=False  # 固定尺寸（导盲设备部署更稳定）
    )
    print(f"✅ 最终模型 ONNX导出完成：{onnx_path3}")
    print("\n🎉 组4 全部训练阶段完成！")
else:
    print("❌ 最终模型文件未找到")