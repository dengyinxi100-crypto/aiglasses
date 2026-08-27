import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import yaml
from ultralytics import YOLO

# 设置中文显示（如果需要可视化）
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]


class RadarCameraDataset(Dataset):
    """雷达和相机多模态数据集类"""

    def __init__(self, list_path, img_size=(640, 640), augment=False):
        self.list_path = list_path
        self.img_size = img_size
        self.augment = augment
        self.samples = self._load_samples()  # 加载样本列表

        if not self.samples:
            raise ValueError(f"在 {list_path} 中未找到任何样本，请检查文件路径和内容")

    def _load_samples(self):
        """从列表文件加载样本"""
        samples = []
        if not os.path.exists(self.list_path):
            raise FileNotFoundError(f"样本列表文件不存在: {self.list_path}")

        with open(self.list_path, 'r', encoding='utf-8') as f:
            for line in f.readlines():
                line = line.strip()
                if not line:
                    continue
                # 分割图像路径和标签路径
                parts = line.split()
                if len(parts) >= 2:
                    img_path, label_path = parts[0], parts[1]
                    # 检查文件是否存在
                    if os.path.exists(img_path) and os.path.exists(label_path):
                        samples.append((img_path, label_path))
                    else:
                        print(f"警告: 跳过无效样本 - 图像或标签不存在: {img_path} {label_path}")
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label_path = self.samples[idx]

        # 加载图像
        img = cv2.imread(img_path)
        if img is None:
            raise ValueError(f"无法读取图像: {img_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, self.img_size)
        img = img.transpose(2, 0, 1) / 255.0  # 归一化并转换为CHW格式

        # 加载标签
        labels = []
        with open(label_path, 'r', encoding='utf-8') as f:
            for line in f.readlines():
                line = line.strip()
                if line:
                    # 假设标签格式: class x_center y_center width height (归一化坐标)
                    parts = list(map(float, line.split()))
                    if len(parts) == 5:
                        labels.append(parts)

        # 转换为张量
        img = torch.from_numpy(img).float()
        labels = torch.from_numpy(np.array(labels)).float()

        return img, labels


def generate_data_lists(base_dir="dataset"):
    """生成训练集和验证集的列表文件"""
    # 确保输出目录存在
    os.makedirs(base_dir, exist_ok=True)

    # 处理训练集和验证集
    for data_type in ["train", "val"]:
        # 定义图像和标签目录
        img_dir = os.path.join(base_dir, "images", data_type)
        label_dir = os.path.join(base_dir, "labels", data_type)

        # 检查目录是否存在
        if not os.path.exists(img_dir):
            raise NotADirectoryError(f"图像目录不存在: {img_dir}")
        if not os.path.exists(label_dir):
            raise NotADirectoryError(f"标签目录不存在: {label_dir}")

        # 生成列表文件路径
        list_file = os.path.join(base_dir, f"{data_type}.txt")

        # 写入样本路径
        with open(list_file, 'w', encoding='utf-8') as f:
            count = 0
            # 遍历所有图像文件
            for img_name in os.listdir(img_dir):
                # 支持常见图像格式
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif')):
                    # 获取图像和标签的基本名称
                    base_name = os.path.splitext(img_name)[0]
                    label_name = f"{base_name}.txt"

                    # 构建完整路径
                    img_path = os.path.abspath(os.path.join(img_dir, img_name))
                    label_path = os.path.abspath(os.path.join(label_dir, label_name))

                    # 检查标签文件是否存在
                    if os.path.exists(label_path):
                        f.write(f"{img_path} {label_path}\n")
                        count += 1

            print(f"已生成 {list_file}，包含 {count} 个样本")

    return os.path.join(base_dir, "train.txt"), os.path.join(base_dir, "val.txt")


def create_data_yaml(base_dir="dataset", class_names=None):
    """创建YOLO格式的数据配置文件"""
    if class_names is None:
        # 默认类别，可以根据实际情况修改
        class_names = ["person", "obstacle", "traffic_light", "sign"]

    yaml_content = {
        "path": os.path.abspath(base_dir),
        "train": "train.txt",
        "val": "val.txt",
        "nc": len(class_names),
        "names": class_names
    }

    yaml_path = os.path.join(base_dir, "data.yaml")
    with open(yaml_path, 'w', encoding='utf-8') as f:
        yaml.dump(yaml_content, f, allow_unicode=True)

    print(f"已生成数据配置文件: {yaml_path}")
    return yaml_path


def train():
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # 生成数据列表和配置文件
    base_dir = "dataset"  # 数据集根目录
    train_list, val_list = generate_data_lists(base_dir)
    data_yaml = create_data_yaml(base_dir)

    # 加载预训练的YOLOv8模型
    model = YOLO('yolov8n.pt')  # 使用nano版本，可根据需要更换为s/m/l/x

    # 训练参数设置
    training_params = {
        "data": data_yaml,
        "epochs": 50,
        "batch": 16,
        "device": 0 if torch.cuda.is_available() else 'cpu',
        "imgsz": 640,
        "lr0": 0.01,
        "weight_decay": 0.0005,
        "momentum": 0.937,
        "project": "radar_camera_results",
        "name": "exp",
        "save": True,
        "cache": False,
        "augment": True,
        "verbose": True,
        "patience": 10,  # 早停 patience
        "seed": 42
    }

    # 开始训练
    print("开始训练...")
    results = model.train(**training_params)

    # 验证模型
    print("开始验证...")
    metrics = model.val()
    print(f"验证结果: {metrics}")

    # 保存最终模型
    final_model_path = os.path.join(training_params["project"], training_params["name"], "weights", "best.pt")
    print(f"模型已保存至: {final_model_path}")

    return results


if __name__ == "__main__":
    # 打印当前工作目录，帮助排查路径问题
    print(f"当前工作目录: {os.getcwd()}")
    train()
