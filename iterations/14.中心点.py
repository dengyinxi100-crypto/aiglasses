import numpy as np
import cv2
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.widgets import Button
import math

# 确保中文显示正常
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]


class SinglePlaneSensorSystem:
    def __init__(self, plane_z=0.5, module_offset=0.02):
        """初始化系统，专注于单一检测平面"""
        # 传感器参数
        self.sensor_spacing = 0.3  # 超声波传感器间距
        self.angle_range = 120  # 探测角度范围（度）
        self.angle_step = 3  # 角度采样步长
        self.max_distance = 6.0  # 最大探测距离
        self.plane_z = plane_z  # 固定检测平面Z坐标（核心：单一平面）
        self.module_offset = module_offset  # 2cm间距

        # 相机参数
        self.camera_matrix = np.array([[1000, 0, 640], [0, 1000, 480], [0, 0, 1]], dtype=np.float32)
        self.dist_coeffs = np.array([-0.3, 0.1, 0.001, 0.002, -0.05], dtype=np.float32)
        self.fx = self.camera_matrix[0, 0]
        self.cy = self.camera_matrix[1, 2]
        self.crop_offset_x = int(module_offset * self.fx)

        # 数据存储
        self.ultrasonic_data1 = None
        self.ultrasonic_data2 = None
        self.plane_point_cloud = None  # 明确为平面点云
        self.detected_objects = None
        self.camera_frame = None
        self.corrected_frame = None

        # 可视化参数
        self.point_fig = None
        self.point_ax = None

    def get_ultrasonic_data(self, object_positions=None):
        """获取超声波数据（仅检测指定平面）"""
        print(f"获取超声波数据（仅检测Z={self.plane_z}平面）...")
        # 强制所有物体位于检测平面
        if object_positions is None:
            self.detected_objects = [
                (0.8, 0.3, self.plane_z),
                (1.5, -0.5, self.plane_z),
                (1.2, 0.9, self.plane_z),
                (2.0, 0.0, self.plane_z)
            ]
        else:
            self.detected_objects = [(x, y, self.plane_z) for x, y, _ in object_positions]

        angles = np.arange(-self.angle_range // 2, self.angle_range // 2 + 1, self.angle_step)
        data1, data2 = [], []

        for angle in angles:
            rad = math.radians(angle)
            min_dist1 = self.max_distance
            # 仅检测指定平面内的物体
            for (x, y, z) in self.detected_objects:
                if not np.isclose(z, self.plane_z):
                    continue  # 过滤非检测平面物体
                rel_x = x + self.sensor_spacing / 2
                rel_y = y
                obj_angle = math.degrees(math.atan2(rel_y, rel_x))
                if abs(obj_angle - angle) < self.angle_step / 2:
                    dist = math.hypot(rel_x, rel_y)
                    min_dist1 = min(min_dist1, dist)
            data1.append((angle, min_dist1))

            min_dist2 = self.max_distance
            for (x, y, z) in self.detected_objects:
                if not np.isclose(z, self.plane_z):
                    continue
                rel_x = x - self.sensor_spacing / 2
                rel_y = y
                obj_angle = math.degrees(math.atan2(rel_y, rel_x))
                if abs(obj_angle - angle) < self.angle_step / 2:
                    dist = math.hypot(rel_x, rel_y)
                    min_dist2 = min(min_dist2, dist)
            data2.append((angle, min_dist2))

        self.ultrasonic_data1 = np.array(data1)
        self.ultrasonic_data2 = np.array(data2)
        return self.ultrasonic_data1, self.ultrasonic_data2

    def generate_plane_point_cloud(self):
        """生成单一平面的点云（Z固定）"""
        if self.ultrasonic_data1 is None or self.ultrasonic_data2 is None:
            raise ValueError("请先获取超声波数据")

        print(f"生成Z={self.plane_z}平面的点云...")
        points = []
        d = self.sensor_spacing

        for angle1, dist1 in self.ultrasonic_data1:
            if dist1 >= self.max_distance:
                continue
            for angle2, dist2 in self.ultrasonic_data2:
                if dist2 >= self.max_distance:
                    continue

                rad1, rad2 = math.radians(angle1), math.radians(angle2)
                A, B = math.cos(rad1), math.sin(rad1)
                C, D = math.cos(rad2), math.sin(rad2)

                denominator = A * D - B * C
                if abs(denominator) < 1e-8:
                    continue

                # 计算坐标（强制Z为检测平面值）
                x_ultra = (B * d / 2 + D * d / 2 + A * dist1 - C * dist2) / denominator
                y_ultra = (A * (-d / 2) * D + C * d / 2 * B + B * C * dist2 - A * D * dist1) / denominator
                x_camera = x_ultra - self.module_offset  # 对齐相机中心

                # 验证点是否在检测平面有效范围内
                if (math.hypot(x_ultra + d / 2, y_ultra) <= dist1 + 0.15 and
                        math.hypot(x_ultra - d / 2, y_ultra) <= dist2 + 0.15):
                    points.append([x_camera, y_ultra, self.plane_z])  # Z固定

        self.plane_point_cloud = np.array(points) if points else np.empty((0, 3))
        print(f"Z={self.plane_z}平面生成 {len(self.plane_point_cloud)} 个点云")
        return self.plane_point_cloud

    def process_camera_frame(self, frame):
        """处理相机帧（保持对齐功能）"""
        self.camera_frame = frame
        h, w = frame.shape[:2]

        new_cam_mat, roi = cv2.getOptimalNewCameraMatrix(
            self.camera_matrix, self.dist_coeffs, (w, h), 1, (w, h)
        )
        corrected = cv2.undistort(frame, self.camera_matrix, self.dist_coeffs, None, new_cam_mat)

        x, y, roi_w, roi_h = roi
        adjusted_x = x + self.crop_offset_x if self.module_offset > 0 else x
        adjusted_x = max(0, min(adjusted_x, w - roi_w))

        self.corrected_frame = corrected[y:y + roi_h, adjusted_x:adjusted_x + roi_w]
        return self.corrected_frame

    def show_plane_point_cloud(self):
        """仅展示超声波检测平面的点云视图（无俯视图）"""
        if self.plane_point_cloud.size == 0:
            print("无平面点云数据可展示")
            return

        # 创建点云专用窗口
        self.point_fig = plt.figure(figsize=(10, 8))
        self.point_ax = self.point_fig.add_subplot(111, projection='3d')

        # 绘制平面点云（用颜色区分X坐标，突出平面分布）
        scatter = self.point_ax.scatter(
            self.plane_point_cloud[:, 0],
            self.plane_point_cloud[:, 1],
            self.plane_point_cloud[:, 2],  # Z固定，体现单一平面
            c=self.plane_point_cloud[:, 0],
            cmap='coolwarm', alpha=0.8, s=20, label=f'Z={self.plane_z}平面点云'
        )

        # 标记模块中心（对齐参考）
        self.point_ax.scatter(0, 0, 0, c='red', s=200, marker='+', label='相机中心')
        self.point_ax.scatter(
            self.module_offset, 0, 0, c='green', s=200, marker='x', label='超声波中心'
        )

        # 标记原始物体位置（验证平面检测准确性）
        for i, (x, y, z) in enumerate(self.detected_objects):
            self.point_ax.scatter(
                x - self.module_offset, y, z,  # 转换到相机坐标系
                c='purple', s=150, marker='*', label=f'物体{i + 1}'
            )

        # 绘制检测平面（透明面，强化平面概念）
        x_range = np.linspace(
            self.plane_point_cloud[:, 0].min() - 0.5 if len(self.plane_point_cloud) else -1,
            self.plane_point_cloud[:, 0].max() + 0.5 if len(self.plane_point_cloud) else 3,
            10
        )
        y_range = np.linspace(
            self.plane_point_cloud[:, 1].min() - 0.5 if len(self.plane_point_cloud) else -1,
            self.plane_point_cloud[:, 1].max() + 0.5 if len(self.plane_point_cloud) else 1,
            10
        )
        X, Y = np.meshgrid(x_range, y_range)
        Z = np.full_like(X, self.plane_z)  # 平面Z固定
        self.point_ax.plot_surface(X, Y, Z, alpha=0.1, color='blue')

        # 设置视图和标签
        self.point_ax.set_title(f'超声波检测平面点云（Z={self.plane_z}米）')
        self.point_ax.set_xlabel('X (米)')
        self.point_ax.set_ylabel('Y (米)')
        self.point_ax.set_zlabel('Z (米)')
        self.point_ax.legend()

        # 添加颜色条
        cbar = self.point_fig.colorbar(scatter)
        cbar.set_label('X坐标值（米）')

        # 仅保留平面相关视角按钮（移除俯视图）
        ax_btn1 = self.point_fig.add_axes([0.3, 0.01, 0.25, 0.05])
        ax_btn2 = self.point_fig.add_axes([0.57, 0.01, 0.25, 0.05])

        # 正视图（沿Z轴看平面，展示X-Y分布）
        btn1 = Button(ax_btn1, f'平面正视图（X-Y）')
        # 侧视图（沿Y轴看，展示X-Z，突出平面位置）
        btn2 = Button(ax_btn2, f'平面侧视图（X-Z）')

        btn1.on_clicked(lambda event: self.set_view(90, 0))  # 正视图角度
        btn2.on_clicked(lambda event: self.set_view(0, 0))  # 侧视图角度

        # 默认显示正视图
        self.set_view(90, 0)
        plt.show()

    def set_view(self, elev, azim):
        """设置视图角度（仅支持平面相关角度）"""
        if self.point_ax:
            self.point_ax.view_init(elev=elev, azim=azim)
            self.point_fig.canvas.draw_idle()

    def visualize_system(self):
        """系统综合视图"""
        if self.plane_point_cloud.size == 0 or self.corrected_frame is None:
            print("缺少数据，无法可视化")
            return

        fig = plt.figure(figsize=(16, 10))

        # 1. 相机矫正对比
        ax1 = fig.add_subplot(221)
        ax1.imshow(cv2.cvtColor(self.camera_frame, cv2.COLOR_BGR2RGB))
        ax1.set_title("原始相机图像")
        ax1.axis('off')

        ax2 = fig.add_subplot(222)
        ax2.imshow(cv2.cvtColor(self.corrected_frame, cv2.COLOR_BGR2RGB))
        ax2.set_title("矫正后图像（已对齐）")
        ax2.axis('off')

        # 2. 超声波数据
        ax3 = fig.add_subplot(223)
        ax3.plot(self.ultrasonic_data1[:, 0], self.ultrasonic_data1[:, 1], 'bo-', label='传感器1')
        ax3.plot(self.ultrasonic_data2[:, 0], self.ultrasonic_data2[:, 1], 'ro-', label='传感器2')
        ax3.set_title('超声波距离数据')
        ax3.set_xlabel('角度 (度)')
        ax3.set_ylabel('距离 (米)')
        ax3.legend()
        ax3.grid(True)

        # 3. 平面点云2D投影（X-Y平面）
        ax4 = fig.add_subplot(224)
        ax4.scatter(
            self.plane_point_cloud[:, 0],
            self.plane_point_cloud[:, 1],
            c=self.plane_point_cloud[:, 0],
            cmap='coolwarm', alpha=0.7, s=30
        )
        ax4.set_title(f'Z={self.plane_z}平面点云2D投影（X-Y）')
        ax4.set_xlabel('X (米)')
        ax4.set_ylabel('Y (米)')
        ax4.grid(True)
        ax4.axis('equal')  # 等比例显示，避免变形

        plt.tight_layout()
        plt.show()


def main():
    # 初始化系统（检测平面Z=0.5米，2cm间距）
    system = SinglePlaneSensorSystem(plane_z=0.5, module_offset=0.02)

    # 获取超声波数据并生成平面点云
    system.get_ultrasonic_data()
    system.generate_plane_point_cloud()

    # 打开相机
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("无法打开相机")
        return

    print("按 'q' 退出，按 's' 显示系统综合视图，按 'p' 显示点云专用视图")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("无法获取帧")
            break

        # 处理相机帧
        corrected = system.process_camera_frame(frame)
        cv2.imshow("相机画面（已对齐）", corrected)

        key = cv2.waitKey(1)
        if key == ord('q'):
            break
        elif key == ord('s'):
            system.visualize_system()
        elif key == ord('p'):
            system.show_plane_point_cloud()  # 点云专用视图

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
