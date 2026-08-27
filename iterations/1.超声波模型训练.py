import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import os
import math
from sklearn.cluster import DBSCAN

# --------------------------
# 1. 基础工具类（标定、点云生成）
# --------------------------
class Calibration:
    """相机与超声波传感器的标定参数"""
    def __init__(self):
        # 相机内参 (fx, fy, cx, cy)
        self.cam_matrix = np.array([[1000.0, 0.0, 640.0],
                                    [0.0, 1000.0, 480.0],
                                    [0.0, 0.0, 1.0]])
        # 超声波到相机的外参（旋转矩阵R和平移向量T）
        self.R = np.array([[1.0, 0.0, 0.0],
                          [0.0, 1.0, 0.0],
                          [0.0, 0.0, 1.0]])  # 简化为单位矩阵
        self.T = np.array([0.2, 0.0, 0.5])  # 超声波在相机前方0.2米，高度0.5米

class UltrasonicPointCloudGenerator:
    """从超声波距离数据生成点云"""
    def __init__(self):
        # 4个传感器布局（x,y,z,水平角θ,垂直角φ，单位：米/弧度）
        self.sensors = [
            (0.0, 0.1, 0.5, np.pi/4, 0),    # 右上，45°
            (0.0, -0.1, 0.5, -np.pi/4, 0),  # 右下，-45°
            (0.0, 0.05, 0.5, np.pi/12, 0),  # 中上，15°
            (0.0, -0.05, 0.5, -np.pi/12, 0) # 中下，-15°
        ]
        self.max_distance = 5.0  # 最大测量距离（米）

    def distance_to_3d(self, sensor_idx, distance):
        """单个距离值转三维坐标"""
        if distance <= 0 or distance > self.max_distance:
            return None
        x0, y0, z0, theta, phi = self.sensors[sensor_idx]
        x = x0 + distance * np.cos(theta) * np.cos(phi)
        y = y0 + distance * np.sin(theta) * np.cos(phi)
        z = z0 + distance * np.sin(phi)
        return (x, y, z)

    def generate_pointcloud(self, distances):
        """从多个距离值生成点云（去重聚类）"""
        if len(distances) != len(self.sensors):
            raise ValueError("距离数据数量必须与传感器数量一致")
        # 转换为三维点
        raw_points = []
        for i, dist in enumerate(distances):
            point = self.distance_to_3d(i, dist)
            if point:
                raw_points.append(point)
        if not raw_points:
            return np.empty((0, 3))
        # DBSCAN聚类去重
        points = np.array(raw_points)
        clustering = DBSCAN(eps=0.3, min_samples=2).fit(points)
        unique_labels = np.unique(clustering.labels_)
        # 取聚类中心作为最终点云
        filtered_points = []
        for label in unique_labels:
            if label == -1:
                continue
            cluster = points[clustering.labels_ == label]
            filtered_points.append(np.mean(cluster, axis=0))
        return np.array(filtered_points)

# --------------------------
# 2. 数据预处理与数据集
# --------------------------
def ultrasonic_pc_to_bev(points, resolution=0.1, x_range=(-2, 2), y_range=(-2, 2)):
    """超声波点云转BEV伪图像（单通道：0=无障碍物，255=有障碍物）"""
    bev_width = int((x_range[1] - x_range[0]) / resolution)
    bev_height = int((y_range[1] - y_range[0]) / resolution)
    bev_img = np.zeros((bev_height, bev_width), dtype=np.uint8)
    for (x, y, z) in points:
        if x_range[0] < x < x_range[1] and y_range[0] < y < y_range[1] and abs(z) < 0.5:
            u = int((x - x_range[0]) / resolution)
            v = int((y - y_range[0]) / resolution)
            if 0 <= u < bev_width and 0 <= v < bev_height:
                bev_img[v, u] = 255  # 标记障碍物
    return np.expand_dims(bev_img, axis=-1)  # (H, W, 1)

class UltrasonicCameraDataset(Dataset):
    """超声波点云+相机图像融合数据集"""
    def __init__(self, data_root, split='train', transform=None):
        self.data_root = data_root
        self.split = split
        self.transform = transform
        self.calib = Calibration()
        self.pc_generator = UltrasonicPointCloudGenerator()
        self.samples = self._load_samples()

    def _load_samples(self):
        """加载样本列表：每行格式 "camera_image_path ultrasonic_data_path label_path" """
        samples = []
        list_path = os.path.join(self.data_root, f'{self.split}.txt')
        with open(list_path, 'r') as f:
            for line in f:
                img_path, ultra_path, label_path = line.strip().split()
                samples.append({
                    'img_path': os.path.join(self.data_root, img_path),
                    'ultra_path': os.path.join(self.data_root, ultra_path),
                    'label_path': os.path.join(self.data_root, label_path)
                })
        return samples

    def _load_ultrasonic_data(self, ultra_path):
        """加载超声波距离数据并生成点云"""
        with open(ultra_path, 'r') as f:
            distances = [float(line.strip()) for line in f.readlines()]
        return self.pc_generator.generate_pointcloud(distances)

    def _parse_labels(self, label_path):
        """解析相机标注（YOLO格式）"""
        labels = []
        with open(label_path, 'r') as f:
            for line in f:
                cls, xc, yc, w, h = map(float, line.split())
                labels.append([cls, xc, yc, w, h])
        return np.array(labels, dtype=np.float32)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        # 1. 加载相机图像
        img = Image.open(sample['img_path']).convert('RGB')
        img = np.array(img)
        # 2. 加载超声波数据→生成点云→转BEV
        pc = self._load_ultrasonic_data(sample['ultra_path'])
        ultra_bev = ultrasonic_pc_to_bev(pc)
        # 3. 加载标注
        labels = self._parse_labels(sample['label_path'])
        # 4. 数据增强
        if self.transform:
            img, ultra_bev, labels = self.transform(img, ultra_bev, labels)
        # 5. 转为Tensor
        img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        ultra_bev = torch.from_numpy(ultra_bev).permute(2, 0, 1).float() / 255.0
        labels = torch.from_numpy(labels)
        return img, ultra_bev, labels

    def __len__(self):
        return len(self.samples)

# --------------------------
# 3. 数据增强
# --------------------------
class Compose:
    def __init__(self, transforms):
        self.transforms = transforms
    def __call__(self, img, ultra_bev, labels):
        for t in self.transforms:
            img, ultra_bev, labels = t(img, ultra_bev, labels)
        return img, ultra_bev, labels

class Resize:
    def __init__(self, size=(320, 320)):  # 超声波场景分辨率可降低
        self.size = size
    def __call__(self, img, ultra_bev, labels):
        img = cv2.resize(img, self.size)
        ultra_bev = cv2.resize(ultra_bev, self.size)
        return img, ultra_bev, labels

class RandomHorizontalFlip:
    def __init__(self, p=0.5):
        self.p = p
    def __call__(self, img, ultra_bev, labels):
        if np.random.random() < self.p:
            img = cv2.flip(img, 1)
            ultra_bev = cv2.flip(ultra_bev, 1)
            labels[:, 1] = 1.0 - labels[:, 1]  # 翻转x中心坐标
        return img, ultra_bev, labels

# --------------------------
# 4. 融合模型
# --------------------------
class FusionModel(nn.Module):
    """轻量级超声波+相机融合模型"""
    def __init__(self, num_classes=5):
        super().__init__()
        # 相机分支（提取视觉特征）
        self.cam_branch = nn.Sequential(
            nn.Conv2d(3, 16, 3, 2, 1),  # 输入3通道RGB
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, 2, 1),
            nn.ReLU()
        )
        # 超声波BEV分支（提取距离特征）
        self.ultra_branch = nn.Sequential(
            nn.Conv2d(1, 16, 3, 2, 1),  # 输入1通道BEV
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, 2, 1),
            nn.ReLU()
        )
        # 融合层
        self.fusion = nn.Sequential(
            nn.Conv2d(64, 32, 1),  # 32+32=64→32
            nn.ReLU()
        )
        # 检测头（类别+边界框）
        self.head = nn.Conv2d(32, num_classes + 5, 1)  # 5=4坐标+1置信度

    def forward(self, img, ultra_bev):
        cam_feat = self.cam_branch(img)        # (B, 32, H, W)
        ultra_feat = self.ultra_branch(ultra_bev)  # (B, 32, H, W)
        fused_feat = torch.cat([cam_feat, ultra_feat], dim=1)  # (B, 64, H, W)
        fused_feat = self.fusion(fused_feat)   # (B, 32, H, W)
        return self.head(fused_feat)

# --------------------------
# 5. 训练主函数
# --------------------------
def train():
    # 配置参数
    config = {
        'data_root': './ultrasonic_camera_dataset',  # 数据集根目录
        'epochs': 20,
        'batch_size': 16,
        'lr': 0.0005,
        'img_size': (320, 320),
        'num_classes': 5  # 例如：0=墙壁,1=桌椅,2=行人,3=门,4=障碍物
    }
    # 设备设置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    # 数据增强
    transform = Compose([
        Resize(config['img_size']),
        RandomHorizontalFlip(p=0.5)
    ])
    # 数据集与加载器
    train_dataset = UltrasonicCameraDataset(
        data_root=config['data_root'],
        split='train',
        transform=transform
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=4
    )
    # 模型与优化器
    model = FusionModel(num_classes=config['num_classes']).to(device)
    criterion = nn.MSELoss()  # 实际使用时替换为YOLO专用损失
    optimizer = optim.Adam(model.parameters(), lr=config['lr'])
    # 训练循环
    model.train()
    for epoch in range(config['epochs']):
        total_loss = 0.0
        for batch_idx, (img, ultra_bev, labels) in enumerate(train_loader):
            img, ultra_bev, labels = img.to(device), ultra_bev.to(device), labels.to(device)
            # 前向传播
            outputs = model(img, ultra_bev)
            # 简化损失计算（需根据实际输出格式调整）
            loss = criterion(outputs.mean(dim=[2,3]), labels.mean(dim=1))
            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            # 打印进度
            if (batch_idx + 1) % 10 == 0:
                print(f"Epoch {epoch+1}/{config['epochs']}, Batch {batch_idx+1}, Loss: {loss.item():.4f}")
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1} 平均损失: {avg_loss:.4f}\n")
    # 保存模型
    torch.save(model.state_dict(), 'ultrasonic_camera_fusion.pth')
    print("模型保存完成")

if __name__ == '__main__':
    train()
