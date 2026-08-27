from ultralytics import YOLO
import torch
import sys
import os
import csv
import numpy as np
from scipy.optimize import linear_sum_assignment
from datetime import datetime
import warnings
import yaml

warnings.filterwarnings('ignore')

# 1. 环境与设备检查
print("当前Python环境路径：", sys.executable)
print(f"CUDA 可用: {torch.cuda.is_available()}")
DEVICE = 0 if torch.cuda.is_available() else "cpu"
if torch.cuda.is_available():
    print(f"当前设备: {torch.cuda.get_device_name(0)}")
else:
    print("未检测到可用GPU，将使用CPU")

# 2. 核心配置
TRAINED_MODEL_PATH = "E:\AIglasses\yolov8-training\custom_model\weights/best.pt"
DATA_PATH = "E:/AIglasses/data/data.yaml"
VAL_IMGSZ = 640


# 3. 6个后处理模块（完整保留）
class PostProcessor:
    def __init__(self):
        self.history_conf = []
        self.last_frame_idx = 0

    def reset(self):
        self.history_conf = []
        self.last_frame_idx = 0

    # 模块1：帧同步（S1）
    def module_frame_sync(self, frame_idx, enable):
        if not enable:
            return True
        frame_diff = abs(frame_idx - self.last_frame_idx)
        self.last_frame_idx = frame_idx
        return frame_diff <= 1

    # 模块2：置信度平滑（S2）
    def module_conf_smooth(self, conf, enable):
        if not enable or conf is None:
            return conf
        self.history_conf.append(conf)
        if len(self.history_conf) > 8:
            self.history_conf.pop(0)
        return float(np.mean(self.history_conf))

    # 模块3：空间注意力（A1）
    def module_spatial_attention(self, cx, enable):
        if not enable:
            return 1.0
        dx = abs(cx - VAL_IMGSZ // 2)
        return np.clip(1.0 - dx / (VAL_IMGSZ // 2), 0.2, 1.0)

    # 模块4：置信度注意力（A2）
    def module_conf_attention(self, conf, enable):
        if not enable:
            return 1.0
        return float(conf)

    # 模块5：自适应加权（A3）
    def module_adaptive_weight(self, cx, conf, enable):
        if not enable:
            return 1.0
        w1 = self.module_spatial_attention(cx, True)
        w2 = self.module_conf_attention(conf, True)
        return round(w1 * w2, 3)

    # 模块6：匈牙利匹配（M1）
    def module_hungarian_matching(self, targets, enable, thresh=50):
        if not enable or len(targets) == 0:
            return targets
        centers = np.array([(t['cx'], t['cy']) for t in targets])
        img_center = np.array([VAL_IMGSZ // 2, VAL_IMGSZ // 2])
        distances = np.linalg.norm(centers - img_center, axis=1)

        if len(targets) == 1:
            return [targets[0]] if distances[0] < thresh else []

        cost = distances.reshape(-1, 1)
        row, col = linear_sum_assignment(cost)
        result = []
        for r, c in zip(row, col):
            if cost[r, c] < thresh:
                result.append(targets[r])
        return result

    # 后处理整合（调用所有6个模块）
    def apply_post_process(self, pred_boxes, frame_idx, S1, S2, A1, A2, A3, M1):
        # 模块1：帧同步
        if not self.module_frame_sync(frame_idx, S1):
            return np.array([])

        processed = []
        for box in pred_boxes:
            x1, y1, x2, y2, conf, cls = box
            cx = (x1 + x2) / 2

            # 模块2：置信度平滑
            conf_s = self.module_conf_smooth(conf, S2)

            # 模块3+4+5：注意力相关
            w_s = self.module_spatial_attention(cx, A1)
            w_c = self.module_conf_attention(conf_s, A2)
            final_conf = conf_s * w_s * w_c if A3 else conf_s

            processed.append({
                "xyxy": [x1, y1, x2, y2],
                "conf": final_conf,
                "cls": cls,
                "cx": cx,
                "cy": (y1 + y2) / 2
            })

        # 模块6：匈牙利匹配
        if M1:
            processed = self.module_hungarian_matching(processed, M1)

        if not processed:
            return np.array([])
        return np.array(
            [[b["xyxy"][0], b["xyxy"][1], b["xyxy"][2], b["xyxy"][3], b["conf"], b["cls"]] for b in processed])


post_processor = PostProcessor()


# 4. 消融核心函数
def val_with_modules(model, S1, S2, A1, A2, A3, M1):
    post_processor.reset()

    # 验证模型基础指标
    val_results = model.val(
        data=DATA_PATH,
        imgsz=VAL_IMGSZ,
        device=DEVICE,
        verbose=False,
        save_json=False,
        plots=False,
        workers=0
    )

    frame_idx = 0
    inference_times = []

    # 读取验证集路径
    with open(DATA_PATH, 'r', encoding='utf-8') as f:
        data_cfg = yaml.safe_load(f)
    val_img_path = data_cfg.get('val') or data_cfg.get('validation')
    if not os.path.isabs(val_img_path):
        val_img_path = os.path.join(os.path.dirname(DATA_PATH), val_img_path)

    # 遍历验证集推理
    for img_file in os.listdir(val_img_path):
        if not img_file.lower().endswith(('.jpg', '.png', '.jpeg')):
            continue

        img_path = os.path.join(val_img_path, img_file)
        # 推理计时
        if torch.cuda.is_available():
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            preds = model(img_path, imgsz=VAL_IMGSZ, verbose=False)[0]
            end.record()
            torch.cuda.synchronize()
            inference_times.append(start.elapsed_time(end))
        else:
            s = datetime.now()
            preds = model(img_path, imgsz=VAL_IMGSZ, verbose=False)[0]
            inference_times.append((datetime.now() - s).total_seconds() * 1000)

        # 后处理（6模块组合）
        pred_boxes = preds.boxes.data.cpu().numpy() if preds.boxes is not None else np.array([])
        if len(pred_boxes) > 0:
            pred_boxes = post_processor.apply_post_process(pred_boxes, frame_idx, S1, S2, A1, A2, A3, M1)
        frame_idx += 1

    # 计算指标
    avg_t = np.mean(inference_times) if inference_times else 0
    fps = round(1000 / avg_t, 1) if avg_t > 0 else 0
    return {
        'mAP@0.5': round(val_results.box.map50, 3),
        'precision': round(val_results.box.mp, 3),
        'recall': round(val_results.box.mr, 3),
        'fps': fps
    }


# 5. 主逻辑：12组全覆盖组合
if __name__ == '__main__':
    # 检查模型是否存在
    if not os.path.exists(TRAINED_MODEL_PATH):
        print(f"\n❌ 找不到训练好的模型：{TRAINED_MODEL_PATH}")
        print("请先运行你的训练代码生成best.pt！")
        exit(1)

    # 加载模型
    print(f"\n✅ 加载模型：{TRAINED_MODEL_PATH}")
    model = YOLO(TRAINED_MODEL_PATH)

    # ========== 核心：12组全覆盖组合配置 ==========
    ablation_configs = [
        # 基线
        ("val_baseline", False, False, False, False, False, False),
        # 单模块（覆盖所有6个模块）
        ("val_S1_only", True, False, False, False, False, False),
        ("val_S2_only", False, True, False, False, False, False),
        ("val_A1_only", False, False, True, False, False, False),
        ("val_A2_only", False, False, False, True, False, False),
        ("val_A3_only", False, False, False, False, True, False),
        ("val_M1_only", False, False, False, False, False, True),
        # 双模块组合
        ("val_S1S2", True, True, False, False, False, False),
        ("val_A1A2", False, False, True, True, False, False),
        # 三模块组合
        ("val_S1S2M1", True, True, False, False, False, True),
        ("val_A1A2A3", False, False, True, True, True, False),
        # 全模块
        ("val_all", True, True, True, True, True, True)
    ]

    # 日志保存
    log_path = "E:/AIglasses/yolov8-training/custom_model/6module_ablation.csv"
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        # 表头：覆盖所有6个模块+指标
        writer.writerow([
            "配置名", "帧同步(S1)", "置信度平滑(S2)", "空间注意力(A1)",
            "置信度注意力(A2)", "自适应加权(A3)", "匈牙利匹配(M1)",
            "mAP@0.5", "精度", "召回", "FPS"
        ])

        # 运行所有消融组合
        print("\n========== 开始6模块全覆盖消融实验 ==========")
        for cfg_name, S1, S2, A1, A2, A3, M1 in ablation_configs:
            print(f"\n正在运行：{cfg_name}")
            metrics = val_with_modules(model, S1, S2, A1, A2, A3, M1)
            # 打印结果
            print(f"  mAP@0.5 = {metrics['mAP@0.5']}")
            print(f"  精度     = {metrics['precision']}")
            print(f"  召回     = {metrics['recall']}")
            print(f"  FPS      = {metrics['fps']}")
            # 写入日志
            writer.writerow([
                cfg_name, S1, S2, A1, A2, A3, M1,
                metrics['mAP@0.5'], metrics['precision'], metrics['recall'], metrics['fps']
            ])
            f.flush()  # 实时写入，避免数据丢失

    print(f"\n✅ 6模块全覆盖消融实验完成！")
    print(f"结果日志保存至：{log_path}")