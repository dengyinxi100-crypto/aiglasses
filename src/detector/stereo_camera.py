"""
单USB双目相机模块（目标产物主相机）
集成标定参数、立体校正、StereoSGBM深度图生成、3D重投影
参考：iterations/17.双目深度生成与测试.py、iterations/17.深度图.py

目标产物使用双目相机作为默认视觉输入设备：
- 左目用于YOLO检测与导航
- 右目用于辅助检测
- 双目视差生成深度图用于避障距离估算
"""
import cv2
import numpy as np

# ============================================================================
# 双目相机标定参数（来自 iterations/17.深度图.py）
# 基线距离约 120mm，分辨率 640x480（单目）
# ============================================================================

LEFT_CAMERA_MATRIX = np.array([
    [416.841180253704, 0.0, 338.485167779639],
    [0., 416.465934495134, 230.419201769346],
    [0., 0., 1.]
], dtype=np.float64)

LEFT_DISTORTION = np.array([
    [-0.0170280933781798, 0.0643596519467521, -0.00161785356900972,
     -0.00330684695473645, 0]
], dtype=np.float64)

RIGHT_CAMERA_MATRIX = np.array([
    [417.765094485395, 0.0, 315.061245379892],
    [0., 417.845058291483, 238.181766936442],
    [0., 0., 1.]
], dtype=np.float64)

RIGHT_DISTORTION = np.array([
    [-0.0394089328586398, 0.131112076868352, -0.00133793245429668,
     -0.00188957913931929, 0]
], dtype=np.float64)

R = np.array([
    [0.999962872853149, 0.00187779299260463, -0.00840992323112715],
    [-0.0018408858041373, 0.999988651353238, 0.00439412154902114],
    [0.00841807904053251, -0.00437847669953504, 0.999954981430194]
], dtype=np.float64)

T = np.array([
    [-120.326603502087],
    [0.199732192805711],
    [-0.203594457929446]
], dtype=np.float64)

SINGLE_EYE_SIZE = (640, 480)


class USBStereoCamera:
    """单USB双目相机 - 目标产物默认相机"""

    def __init__(self, cam_id: int = 0, resolution: tuple = (1280, 480),
                 use_rectify: bool = True):
        """
        Args:
            cam_id: 摄像头设备ID
            resolution: 双目分辨率（宽x高），宽高比需≈2:1
            use_rectify: 是否启用立体校正
        """
        self.cam_id = cam_id
        self.use_rectify = use_rectify

        self.cam = cv2.VideoCapture(cam_id, cv2.CAP_DSHOW)
        if not self.cam.isOpened():
            raise RuntimeError(f"无法打开摄像头 cam_id={cam_id}")

        self.actual_w, self.actual_h = self._set_resolution(resolution)
        self._init_rectification()
        self._init_stereo_matcher()
        self._init_depth_colormap()

        print(f"[STEREO] 初始化完成: {self.actual_w}x{self.actual_h}, "
              f"单目{self.single_w}x{self.single_h}, "
              f"立体校正={'启用' if use_rectify else '禁用'}")

    def _init_rectification(self):
        """初始化立体校正映射表"""
        self.single_w = self.actual_w // 2
        self.single_h = self.actual_h

        self.R1, self.R2, self.P1, self.P2, self.Q, _, _ = cv2.stereoRectify(
            LEFT_CAMERA_MATRIX, LEFT_DISTORTION,
            RIGHT_CAMERA_MATRIX, RIGHT_DISTORTION,
            SINGLE_EYE_SIZE, R, T
        )

        self.left_map1, self.left_map2 = cv2.initUndistortRectifyMap(
            LEFT_CAMERA_MATRIX, LEFT_DISTORTION,
            self.R1, self.P1, SINGLE_EYE_SIZE, cv2.CV_16SC2
        )
        self.right_map1, self.right_map2 = cv2.initUndistortRectifyMap(
            RIGHT_CAMERA_MATRIX, RIGHT_DISTORTION,
            self.R2, self.P2, SINGLE_EYE_SIZE, cv2.CV_16SC2
        )

        self.Q_matrix = self.Q

    def _init_stereo_matcher(self):
        """初始化StereoSGBM立体匹配器"""
        self.stereo = cv2.StereoSGBM_create(
            minDisparity=1,
            numDisparities=64,
            blockSize=8,
            P1=8 * 3 * 8 * 8,
            P2=32 * 3 * 8 * 8,
            disp12MaxDiff=-1,
            preFilterCap=140,
            uniquenessRatio=1,
            speckleWindowSize=100,
            speckleRange=100,
            mode=cv2.STEREO_SGBM_MODE_HH
        )

    def _init_depth_colormap(self):
        """初始化深度图颜色映射"""
        self._colormap = cv2.COLORMAP_JET

    def _set_resolution(self, target: tuple) -> tuple:
        """自动选择双目分辨率"""
        candidates = [
            (1920, 960), (2560, 720), (1280, 480), target,
            (3840, 1080), (2160, 1080), (3040, 1520), (3840, 1520),
        ]
        for w, h in candidates:
            self.cam.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            self.cam.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
            aw = int(self.cam.get(cv2.CAP_PROP_FRAME_WIDTH))
            ah = int(self.cam.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if aw > 0 and ah > 0 and (aw / ah >= 1.8):
                return aw, ah
        return (int(self.cam.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(self.cam.get(cv2.CAP_PROP_FRAME_HEIGHT)))

    def read(self) -> tuple:
        """
        获取左右目画面 + 彩色深度图

        Returns:
            (left_raw, right_raw, left_rectified, right_rectified, depth_colored, depth_3d)
        """
        ret, frame = self.cam.read()
        if not ret:
            return None, None, None, None, None, None

        hw = self.actual_w // 2
        left_raw = frame[:, :hw]
        right_raw = frame[:, hw:]

        if left_raw.shape[1] != SINGLE_EYE_SIZE[0] or left_raw.shape[0] != SINGLE_EYE_SIZE[1]:
            left_raw = cv2.resize(left_raw, SINGLE_EYE_SIZE)
            right_raw = cv2.resize(right_raw, SINGLE_EYE_SIZE)

        if not self.use_rectify:
            left_gray = cv2.cvtColor(left_raw, cv2.COLOR_BGR2GRAY)
            right_gray = cv2.cvtColor(right_raw, cv2.COLOR_BGR2GRAY)
            left_rectified = left_raw.copy()
            right_rectified = right_raw.copy()
        else:
            left_gray = cv2.cvtColor(left_raw, cv2.COLOR_BGR2GRAY)
            right_gray = cv2.cvtColor(right_raw, cv2.COLOR_BGR2GRAY)
            left_gray_rect = cv2.remap(left_gray, self.left_map1, self.left_map2,
                                       cv2.INTER_LINEAR)
            right_gray_rect = cv2.remap(right_gray, self.right_map1, self.right_map2,
                                        cv2.INTER_LINEAR)
            left_rectified = cv2.remap(left_raw, self.left_map1, self.left_map2,
                                       cv2.INTER_LINEAR)
            right_rectified = cv2.remap(right_raw, self.right_map1, self.right_map2,
                                        cv2.INTER_LINEAR)
            left_gray = left_gray_rect
            right_gray = right_gray_rect

        disparity = self.stereo.compute(left_gray, right_gray).astype(np.float32) / 16.0

        depth_colored = cv2.applyColorMap(
            cv2.convertScaleAbs(disparity, alpha=255 / 16), self._colormap
        )

        depth_3d = cv2.reprojectImageTo3D(disparity.astype(np.float32) * 16,
                                          self.Q_matrix, handleMissingValues=True)

        return left_raw, right_raw, left_rectified, right_rectified, depth_colored, depth_3d

    def read_stereo(self) -> tuple:
        """
        简化接口：获取左目校正画面 + 右目校正画面 + 深度图

        Returns:
            (left_rectified, right_rectified, depth_colored, depth_3d)
        """
        result = self.read()
        if result[0] is None:
            return None, None, None, None
        _, _, left_rect, right_rect, depth_col, depth_3d = result
        return left_rect, right_rect, depth_col, depth_3d

    def get_distance_at(self, depth_3d: np.ndarray, x: int, y: int) -> float:
        """
        获取指定像素点的真实距离（米）

        Args:
            depth_3d: read()返回的3D深度图
            x, y: 图像坐标
        Returns:
            距离（米），失败返回 -1
        """
        h, w = depth_3d.shape[:2]
        if x < 0 or x >= w or y < 0 or y >= h:
            return -1.0
        z = depth_3d[y, x, 2]
        if z <= 0 or np.isinf(z) or np.isnan(z):
            return -1.0
        return z / 1000.0

    def get_min_distance_in_region(self, depth_3d: np.ndarray,
                                   x1: int, y1: int,
                                   x2: int, y2: int) -> float:
        """
        获取矩形区域内最近距离

        Args:
            depth_3d: read()返回的3D深度图
            x1, y1, x2, y2: 矩形区域
        Returns:
            最近距离（米），失败返回 -1
        """
        h, w = depth_3d.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x1 >= x2 or y1 >= y2:
            return -1.0

        region = depth_3d[y1:y2, x1:x2, 2]
        valid = region[(region > 0) & np.isfinite(region)]
        if len(valid) == 0:
            return -1.0
        return np.min(valid) / 1000.0

    @property
    def single_width(self) -> int:
        return self.actual_w // 2

    @property
    def single_height(self) -> int:
        return self.actual_h

    def release(self):
        if self.cam.isOpened():
            self.cam.release()
        print("[STEREO] 相机已释放")
