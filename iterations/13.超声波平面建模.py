import math

import cv2
import matplotlib.pyplot as plt
import numpy as np

# 确保中文显示正常
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]


class UltrasonicPlane3DReconstructor:
    def __init__(self, plane_z=0.5):
        # 传感器参数设置
        self.sensor_distance = 0.5  # 两个传感器之间的距离，单位：米
        self.angle_range = 90  # 传感器可探测角度范围，单位：度
        self.angle_step = 5  # 角度采样步长，单位：度
        self.max_distance = 5.0  # 最大探测距离，单位：米
        self.plane_z = plane_z  # 关注的平面z坐标

        # 初始化数据存储变量
        self.sensor1_data = None  # 传感器1数据 (角度, 距离)
        self.sensor2_data = None  # 传感器2数据 (角度, 距离)
        self.point_cloud = None  # 三维点云数据（位于指定平面上）

    def simulate_sensor_data(self, object_positions=None):
        """模拟两个超声波传感器的数据，专注于指定平面上的物体"""
        print("正在模拟传感器数据...")
        # 如果没有提供物体位置，使用默认位置（都位于关注的平面上）
        if object_positions is None:
            object_positions = [
                (1.0, 0.5, self.plane_z),  # (x, y, z) 单位：米
                (2.0, -0.8, self.plane_z),
                (1.5, 1.2, self.plane_z),
                (3.0, 0.0, self.plane_z)
            ]
        else:
            # 确保所有物体都位于关注的平面上
            object_positions = [(x, y, self.plane_z) for x, y, _ in object_positions]
        # 生成采样角度
        angles = np.arange(-self.angle_range // 2, self.angle_range // 2 + 1, self.angle_step)
        # 传感器1数据 (位于(-sensor_distance/2, 0, 0))
        s1_data = []
        # 传感器2数据 (位于(sensor_distance/2, 0, 0))
        s2_data = []
        for angle in angles:
            # 转换角度为弧度
            rad = math.radians(angle)
            # 传感器1检测
            min_dist_s1 = self.max_distance
            for (x, y, z) in object_positions:
                # 计算物体相对传感器1的位置
                rel_x = x + self.sensor_distance / 2
                rel_y = y
                # 计算物体相对于传感器1的角度
                obj_angle = math.degrees(math.atan2(rel_y, rel_x))
                # 如果物体在当前检测角度附近
                if abs(obj_angle - angle) < self.angle_step / 2:
                    dist = math.sqrt(rel_x ** 2 + rel_y ** 2)
                    if dist < min_dist_s1:
                        min_dist_s1 = dist
            s1_data.append((angle, min_dist_s1))
            # 传感器2检测
            min_dist_s2 = self.max_distance
            for (x, y, z) in object_positions:
                # 计算物体相对传感器2的位置
                rel_x = x - self.sensor_distance / 2
                rel_y = y
                # 计算物体相对于传感器2的角度
                obj_angle = math.degrees(math.atan2(rel_y, rel_x))
                # 如果物体在当前检测角度附近
                if abs(obj_angle - angle) < self.angle_step / 2:
                    dist = math.sqrt(rel_x ** 2 + rel_y ** 2)
                    if dist < min_dist_s2:
                        min_dist_s2 = dist
            s2_data.append((angle, min_dist_s2))
        self.sensor1_data = np.array(s1_data)
        self.sensor2_data = np.array(s2_data)
        return self.sensor1_data, self.sensor2_data

    def generate_plane_point_cloud(self):
        """根据两个传感器的数据生成指定平面上的三维点云"""
        if self.sensor1_data is None or self.sensor2_data is None:
            raise ValueError("请先获取或模拟传感器数据")
        print(f"正在生成Z={self.plane_z}平面上的三维点云...")
        points = []
        # 遍历两个传感器的所有角度组合，计算交点
        for angle1, dist1 in self.sensor1_data:
            if dist1 >= self.max_distance:
                continue
            for angle2, dist2 in self.sensor2_data:
                if dist2 >= self.max_distance:
                    continue
                # 转换角度为弧度
                rad1 = math.radians(angle1)
                rad2 = math.radians(angle2)
                # 解三角形，计算交点坐标
                # 传感器1位于(-d/2, 0)，传感器2位于(d/2, 0)，d为传感器间距
                d = self.sensor_distance
                A = math.cos(rad1)
                B = math.sin(rad1)
                C = math.cos(rad2)
                D = math.sin(rad2)
                # 计算交点
                denominator = A * D - B * C
                if abs(denominator) < 1e-8:  # 避免除以零
                    continue
                x = (B * d / 2 + D * d / 2 + A * dist1 - C * dist2) / denominator
                y = (A * (-d / 2) * D + C * d / 2 * B + B * C * dist2 - A * D * dist1) / denominator
                # 检查点是否在两个传感器的探测范围内
                if math.sqrt((x + d / 2) ** 2 + y ** 2) <= dist1 + 0.1 and \
                        math.sqrt((x - d / 2) ** 2 + y ** 2) <= dist2 + 0.1:
                    # 点位于关注的平面上
                    points.append([x, y, self.plane_z])

        # 确保点云是二维数组，如果没有点则创建空的二维数组
        if len(points) == 0:
            self.point_cloud = np.empty((0, 3))  # 空的二维数组，形状为(0,3)
            print("警告：未生成任何点云数据，请检查传感器参数或物体位置")
        else:
            self.point_cloud = np.array(points)
        return self.point_cloud

    def create_plane_image(self, resolution=0.05, size=200):
        """创建平面的2D投影图像用于轮廓检测"""
        if self.point_cloud is None or len(self.point_cloud) == 0:
            raise ValueError("请先生成有效的点云数据")
        # 创建空白图像
        img = np.ones((size, size), dtype=np.uint8) * 255
        # 将点云投影到平面图像
        center = size // 2
        scale = 1 / resolution  # 缩放因子
        for x, y, _ in self.point_cloud:
            # 将坐标转换为图像像素
            px = int(center + x * scale)
            py = int(center + y * scale)
            # 确保点在图像范围内
            if 0 <= px < size and 0 <= py < size:
                # 绘制点（扩大为小圆形以便检测）
                cv2.circle(img, (px, py), 2, 0, -1)
        # 对图像进行模糊处理，使相邻点连接
        img = cv2.GaussianBlur(img, (5, 5), 0)
        # 阈值处理
        _, img = cv2.threshold(img, 200, 255, cv2.THRESH_BINARY_INV)
        return img

    def detect_and_draw_contours(self, img):
        """检测并绘制平面上物体的轮廓"""
        # 查找轮廓 - 使用cv2.findContours()
        contours, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        # 创建彩色图像用于绘制
        color_img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        # 绘制轮廓 - 使用cv2.drawContours()
        cv2.drawContours(color_img, contours, -1, (0, 255, 0), 2)
        # 计算并标记每个轮廓的中心
        for i, contour in enumerate(contours):
            M = cv2.moments(contour)
            if M["m00"] != 0:
                cX = int(M["m10"] / M["m00"])
                cY = int(M["m01"] / M["m00"])
                cv2.circle(color_img, (cX, cY), 5, (0, 0, 255), -1)
                cv2.putText(color_img, f"物体 {i + 1}", (cX - 20, cY - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        return color_img, contours

    def reconstruct_plane_shape(self, contours, img_size=200, resolution=0.05):
        """从轮廓重构平面上的形状"""
        objects = []
        center = img_size // 2
        scale = 1 / resolution
        for contour in contours:
            # 转换轮廓坐标到实际坐标
            real_contour = []
            for point in contour:
                px, py = point[0]
                x = (px - center) / scale
                y = (py - center) / scale
                real_contour.append((x, y, self.plane_z))  # 保持z坐标为平面值
            # 计算物体边界框
            xs = [p[0] for p in real_contour]
            ys = [p[1] for p in real_contour]
            min_x, max_x = min(xs), max(xs)
            min_y, max_y = min(ys), max(ys)
            objects.append({
                "contour": np.array(real_contour),
                "bounding_box": (min_x, max_x, min_y, max_y, self.plane_z, self.plane_z),
                "center": ((min_x + max_x) / 2, (min_y + max_y) / 2, self.plane_z)
            })
        return objects

    def visualize_results(self, plane_img, contour_img, objects):
        """可视化所有结果"""
        fig = plt.figure(figsize=(15, 10))
        # 1. 传感器数据可视化
        ax1 = fig.add_subplot(221)
        ax1.plot(self.sensor1_data[:, 0], self.sensor1_data[:, 1], 'bo-', label='传感器1')
        ax1.plot(self.sensor2_data[:, 0], self.sensor2_data[:, 1], 'ro-', label='传感器2')
        ax1.set_title('超声波传感器数据')
        ax1.set_xlabel('角度 (度)')
        ax1.set_ylabel('距离 (米)')
        ax1.legend()
        ax1.grid(True)
        # 2. 平面点云图像（用于轮廓检测的基础）
        ax2 = fig.add_subplot(222)
        ax2.imshow(plane_img, cmap='gray')
        ax2.set_title(f'Z={self.plane_z}平面点云图像')
        ax2.axis('off')
        # 3. 轮廓检测结果
        ax3 = fig.add_subplot(223)
        ax3.imshow(cv2.cvtColor(contour_img, cv2.COLOR_BGR2RGB))
        ax3.set_title('平面轮廓检测结果')
        ax3.axis('off')
        # 4. 三维平面形状展示
        ax4 = fig.add_subplot(224, projection='3d')
        # 绘制点云（添加检查确保点云有效）
        if self.point_cloud is not None and len(self.point_cloud) > 0 and self.point_cloud.ndim == 2:
            ax4.scatter(self.point_cloud[:, 0], self.point_cloud[:, 1], self.point_cloud[:, 2],
                        c='b', marker='o', alpha=0.5, label='点云数据')
        else:
            ax4.text(0, 0, 0, '无有效点云数据', ha='center')
        # 绘制物体轮廓和边界框
        colors = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0)]
        for i, obj in enumerate(objects):
            color = colors[i % len(colors)]
            # 绘制轮廓
            contour_3d = obj['contour']
            ax4.plot(contour_3d[:, 0], contour_3d[:, 1], contour_3d[:, 2],
                     color=color, linewidth=2)
            # 绘制边界框
            min_x, max_x, min_y, max_y, min_z, max_z = obj['bounding_box']
            x = [min_x, max_x, max_x, min_x, min_x]
            y = [min_y, min_y, max_y, max_y, min_y]
            z = [min_z, min_z, min_z, min_z, min_z]
            ax4.plot(x, y, z, 'k-', linewidth=1)
            # 标记中心点
            cx, cy, cz = obj['center']
            ax4.scatter(cx, cy, cz, color=color, s=100, marker='*', label=f'物体 {i + 1} 中心')
        ax4.set_title(f'Z={self.plane_z}平面三维形状')
        ax4.set_xlabel('X (米)')
        ax4.set_ylabel('Y (米)')
        ax4.set_zlabel('Z (米)')
        ax4.legend()
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    # 可以指定关注的平面z坐标，默认为0.5米
    target_plane_z = 0.5
    reconstructor = UltrasonicPlane3DReconstructor(plane_z=target_plane_z)
    # 模拟传感器数据
    reconstructor.simulate_sensor_data()
    # 生成指定平面上的三维点云
    reconstructor.generate_plane_point_cloud()
    # 检查点云是否有效
    if reconstructor.point_cloud is None or len(reconstructor.point_cloud) == 0:
        print("无法生成有效点云数据，程序终止")
    else:
        # 创建平面的2D图像用于轮廓检测
        plane_image = reconstructor.create_plane_image()
        # 检测并绘制轮廓
        contour_img, contours = reconstructor.detect_and_draw_contours(plane_image)
        # 重构平面上的形状
        objects = reconstructor.reconstruct_plane_shape(contours)
        # 可视化所有结果
        reconstructor.visualize_results(plane_image, contour_img, objects)
        print(f"Z={target_plane_z}平面的三维信息处理完成！")
