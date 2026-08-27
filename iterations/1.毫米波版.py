import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import os
import math


# --------------------------
# 1. 标定与坐标转换工具
# --------------------------
class Calibration:
    """毫米波雷达与相机的标定参数"""

    def __init__(self):
        # 相机内参矩阵 (fx, fy, cx, cy)
        self.cam_matrix = np.array([[1000.0, 0.0, 640.0],
                                    [0.0, 1000.0, 480.0],
                                    [0.0, 0.0, 1.0]])
        # 雷达到相机的外参（旋转矩阵R和平移向量T）
        self.R = np.array([[0.999, 0.01, 0.02],
                           [-0.01, 0.999, -0.03],
                           [-0.02, 0.03, 0.999]])  # 旋转矩阵
        self.T = np.array([0.1, 0.05, 0.3])  # 平移向量（米）


def camera_bbox_to_radar(cam_bbox, calib, img_size=(1280, 720),
                         radar_resolution=0.1, x_range=(-10, 10), y_range=(-10, 10)):
    """将相机2D边界框映射到雷达BEV坐标系"""
    x1, y1, x2, y2 = cam_bbox
    img_w, img_h = img_size
    # 计算相机边界框中心（像素坐标）
    center_u = (x1 + x2) / 2
    center_v = (y1 + y2) / 2
    # 估计目标深度（可根据实际场景调整）
    estimated_depth = 5.0  # 假设目标距离相机5米
    # 转换为相机3D坐标
    X_cam = (center_u - calib.cam_matrix[0, 2]) * estimated_depth / calib.cam_matrix[0, 0]
    Y_cam = (center_v - calib.cam_matrix[1, 2]) * estimated_depth / calib.cam_matrix[1, 1]
    Z_cam = estimated_depth
    cam_3d = np.array([X_cam, Y_cam, Z_cam])
    # 转换到雷达坐标系
    radar_3d = calib.R.T @ (cam_3d - calib.T)  # 外参逆变换
    radar_x, radar_y = radar_3d[0], radar_3d[1]
    # 映射到雷达BEV像素坐标
    bev_u = int((radar_x - x_range[0]) / radar_resolution)
    bev_v = int((radar_y - y_range[0]) / radar_resolution)
    # 计算BEV边界框大小
    box_physical_size = max(0.5, estimated_depth * 0.1)  # 动态调整
    box_pixel_size = int(box_physical_size / radar_resolution)
    bev_x1 = np.clip(bev_u - box_pixel_size // 2, 0, int((x_range[1] - x_range[0]) / radar_resolution))
    bev_y1 = np.clip(bev_v - box_pixel_size // 2, 0, int((y_range[1] - y_range[0]) / radar_resolution))
    bev_x2 = np.clip(bev_u + box_pixel_size // 2, 0, int((x_range[1] - x_range[0]) / radar_resolution))
    bev_y2 = np.clip(bev_v + box_pixel_size // 2, 0, int((y_range[1] - y_range[0]) / radar_resolution))
    return [bev_x1, bev_y1, bev_x2, bev_y2]


# --------------------------
# 2. 数据预处理与数据集
# --------------------------
def radar_pc_to_bev(points, resolution=0.1, x_range=(-10, 10), y_range=(-10, 10)):
    """毫米波雷达点云转BEV伪图像（3通道：距离/速度/强度）"""
    # 过滤感兴趣区域
    mask = (points[:, 0] > x_range[0]) & (points[:, 0] < x_range[1]) & \
           (points[:, 1] > y_range[0]) & (points[:, 1] < y_range[1])
    points = points[mask]
    # 计算BEV尺寸
    bev_width = int((x_range[1] - x_range[0]) / resolution)
    bev_height = int((y_range[1] - y_range[0]) / resolution)
    # 初始化3通道BEV图像
    bev_img = np.zeros((bev_height, bev_width, 3), dtype=np.uint8)
    if len(points) == 0:
        return bev_img
    # 填充BEV图像
    for p in points:
        x, y, z, velocity, intensity = p
        u = int((x - x_range[0]) / resolution)
        v = int((y - y_range[0]) / resolution)
        if 0 <= u < bev_width and 0 <= v < bev_height:
            # 通道0：距离（归一化）
            bev_img[v, u, 0] = int(255 * (x - x_range[0]) / (x_range[1] - x_range[0]))
            # 通道1：速度（-5~5m/s归一化）
            vel_norm = np.clip((velocity + 5) / 10.0, 0, 1)
            bev_img[v, u, 1] = int(vel_norm * 255)
            # 通道2：反射强度（归一化）
            bev_img[v, u, 2] = int(np.clip(intensity * 255, 0, 255))
    return bev_img


class RadarCameraDataset(Dataset):
    """毫米波雷达+相机融合数据集"""

    def __init__(self, data_root, split='train', transform=None):
        self.data_root = data_root
        self.split = split
        self.transform = transform
        self.calib = Calibration()
        self.radar_resolution = 0.1
        self.x_range = (-10, 10)
        self.y_range = (-10, 10)
        self.samples = self._load_samples()

    def _load_samples(self):
        """加载样本列表：每行 "camera_image radar_pc label" """
        samples = []
        list_path = os.path.join(self.data_root, f'{self.split}.txt')
        with open(list_path, 'r') as f:
            for line in f:
                img_path, radar_path, label_path = line.strip().split()
                samples.append({
                    'img_path': os.path.join(self.data_root, img_path),
                    'radar_path': os.path.join(self.data_root, radar_path),
                    'label_path': os.path.join(self.data_root, label_path)
                })
        return samples

    def _parse_camera_labels(self, label_path):
        """解析相机标注（YOLO格式）"""
        labels = []
        with open(label_path, 'r') as f:
            for line in f:
                cls, xc, yc, w, h = map(float, line.strip().split())
                img_w, img_h = 1280, 720  # 相机图像尺寸
                x1 = (xc - w / 2) * img_w
                y1 = (yc - h / 2) * img_h
                x2 = (xc + w / 2) * img_w
                y2 = (yc + h / 2) * img_h
                labels.append({'class': int(cls), 'bbox': [x1, y1, x2, y2]})
        return labels

    def __getitem__(self, idx):
        sample = self.samples[idx]
        # 1. 加载相机图像
        img = Image.open(sample['img_path']).convert('RGB')
        img = np.array(img)
        # 2. 加载雷达点云并转BEV
        radar_points = np.load(sample['radar_path'])  # N×5 [x,y,z,velocity,intensity]
        radar_bev = radar_pc_to_bev(radar_points, self.radar_resolution, self.x_range, self.y_range)
        # 3. 加载并转换标注
        cam_labels = self._parse_camera_labels(sample['label_path'])
        labels = []
        for label in cam_labels:
            cls = label['class']
            x1, y1, x2, y2 = label['bbox']
            # 转换为归一化坐标
            xc = (x1 + x2) / 2 / img.shape[1]
            yc = (y1 + y2) / 2 / img.shape[0]
            w = (x2 - x1) / img.shape[1]
            h = (y2 - y1) / img.shape[0]
            labels.append([cls, xc, yc, w, h])
        labels = np.array(labels, dtype=np.float32)
        # 4. 数据增强
        if self.transform:
            img, radar_bev, labels = self.transform(img, radar_bev, labels)
        # 5. 转为Tensor
        img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        radar_bev = torch.from_numpy(radar_bev).permute(2, 0, 1).float() / 255.0
        labels = torch.from_numpy(labels)
        return img, radar_bev, labels

    def __len__(self):
        return len(self.samples)


# --------------------------
# 3. 数据增强
# --------------------------
class Compose:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, img, radar_bev, labels):
        for t in self.transforms:
            img, radar_bev, labels = t(img, radar_bev, labels)
        return img, radar_bev, labels


class Resize:
    def __init__(self, size=(640, 640)):
        self.size = size

    def __call__(self, img, radar_bev, labels):
        img = cv2.resize(img, self.size)
        radar_bev = cv2.resize(radar_bev, self.size)
        return img, radar_bev, labels


class RandomHorizontalFlip:
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, img, radar_bev, labels):
        if np.random.random() < self.p:
            img = cv2.flip(img, 1)
            radar_bev = cv2.flip(radar_bev, 1)
            labels[:, 1] = 1.0 - labels[:, 1]  # 翻转x中心
        return img, radar_bev, labels


# --------------------------
# 4. 融合模型（带注意力机制）
# --------------------------
class CrossModalAttention(nn.Module):
    """跨模态注意力融合模块"""

    def __init__(self, dim):
        super().__init__()
        self.query = nn.Conv2d(dim, dim, 1)  # 相机特征作为查询
        self.key = nn.Conv2d(dim, dim, 1)  # 雷达特征作为键
        self.value = nn.Conv2d(dim, dim, 1)  # 雷达特征作为值
        self.out_conv = nn.Conv2d(dim, dim, 1)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, cam_feat, radar_feat):
        B, C, H, W = cam_feat.shape
        q = self.query(cam_feat).view(B, C, -1)  # (B, C, H*W)
        k = self.key(radar_feat).view(B, C, -1)  # (B, C, H*W)
        v = self.value(radar_feat).view(B, C, -1)  # (B, C, H*W)
        # 计算注意力权重
        attn = torch.bmm(q.transpose(1, 2), k) / math.sqrt(C)  # (B, H*W, H*W)
        attn = self.softmax(attn)
        # 加权融合
        fused_radar = torch.bmm(v, attn.transpose(1, 2)).view(B, C, H, W)
        return self.out_conv(cam_feat + fused_radar)  # 残差连接


class FusionModel(nn.Module):
    """毫米波雷达+相机融合检测模型"""

    def __init__(self, num_classes=10):
        super().__init__()
        # 共享卷积backbone
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, 2, 1),
            nn.ReLU()
        )
        # 跨模态注意力融合
        self.attention = CrossModalAttention(dim=128)
        # 检测头
        self.head = nn.Conv2d(128, num_classes + 5, 1)  # 类别+边界框

    def forward(self, img, radar_bev):
        cam_feat = self.backbone(img)  # 相机特征 (B, 128, H, W)
        radar_feat = self.backbone(radar_bev)  # 雷达特征 (B, 128, H, W)
        fused_feat = self.attention(cam_feat, radar_feat)  # 融合特征
        return self.head(fused_feat)


# --------------------------
# 5. 训练主函数
# --------------------------
def train():
    config = {
        'data_root': './mmwave_camera_dataset',  # 数据集路径
        'epochs': 30,
        'batch_size': 8,
        'lr': 0.001,
        'img_size': (640, 640),
        'num_classes': 10  # 目标类别数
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
    train_dataset = RadarCameraDataset(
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
        for batch_idx, (img, radar_bev, labels) in enumerate(train_loader):
            img, radar_bev, labels = img.to(device), radar_bev.to(device), labels.to(device)
            # 前向传播
            outputs = model(img, radar_bev)
            # 简化损失计算
            loss = criterion(outputs.mean(dim=[2, 3]), labels.mean(dim=1))
            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            # 打印进度
            if (batch_idx + 1) % 10 == 0:
                print(f"Epoch {epoch + 1}/{config['epochs']}, Batch {batch_idx + 1}, Loss: {loss.item():.4f}")
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch + 1} 平均损失: {avg_loss:.4f}\n")
    # 保存模型
    torch.save(model.state_dict(), 'mmwave_camera_fusion.pth')
    print("模型保存完成")


if __name__ == '__main__':
    train()
