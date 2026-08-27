import math
import time
import threading
from dataclasses import dataclass
from typing import Optional, Tuple

@dataclass
class IMUData:
    ax: float
    ay: float
    az: float
    gx: float
    gy: float
    gz: float
    timestamp: float = 0.0

@dataclass
class Orientation:
    roll: float
    pitch: float
    yaw: float
    timestamp: float = 0.0

class IMUProcessor:
    def __init__(self, sample_rate: float = 100.0):
        self.sample_rate = sample_rate
        self.dt = 1.0 / sample_rate
        self.roll = 0.0
        self.pitch = 0.0
        self.yaw = 0.0
        self.alpha = 0.98
        self.g_bias = [0.0, 0.0, 0.0]
        self.calibrating = False
        self.calibration_samples = 0
        self.calibration_buffers = [[], [], []]
        self.lock = threading.Lock()
        
    def calibrate(self, samples: int = 100):
        self.calibrating = True
        self.calibration_samples = samples
        self.calibration_buffers = [[], [], []]
        
    def _finish_calibration(self):
        if self.calibration_buffers[0]:
            self.g_bias[0] = sum(self.calibration_buffers[0]) / len(self.calibration_buffers[0])
            self.g_bias[1] = sum(self.calibration_buffers[1]) / len(self.calibration_buffers[1])
            self.g_bias[2] = sum(self.calibration_buffers[2]) / len(self.calibration_buffers[2])
        self.calibrating = False
        
    def update(self, imu_data: IMUData):
        with self.lock:
            ax, ay, az = imu_data.ax, imu_data.ay, imu_data.az
            gx, gy, gz = imu_data.gx, imu_data.gy, imu_data.gz
            
            if self.calibrating:
                self.calibration_buffers[0].append(gx)
                self.calibration_buffers[1].append(gy)
                self.calibration_buffers[2].append(gz)
                if len(self.calibration_buffers[0]) >= self.calibration_samples:
                    self._finish_calibration()
                return None
            
            gx -= self.g_bias[0]
            gy -= self.g_bias[1]
            gz -= self.g_bias[2]
            
            self.roll += gx * self.dt
            self.pitch += gy * self.dt
            self.yaw += gz * self.dt
            
            acc_roll = math.atan2(ay, az)
            acc_pitch = math.atan2(-ax, math.sqrt(ay**2 + az**2))
            
            self.roll = self.alpha * self.roll + (1 - self.alpha) * acc_roll
            self.pitch = self.alpha * self.pitch + (1 - self.alpha) * acc_pitch
            self.pitch = max(-math.pi/2, min(math.pi/2, self.pitch))
            
            return Orientation(
                roll=math.degrees(self.roll),
                pitch=math.degrees(self.pitch),
                yaw=math.degrees(self.yaw),
                timestamp=imu_data.timestamp
            )
    
    def get_orientation(self) -> Orientation:
        with self.lock:
            return Orientation(
                roll=math.degrees(self.roll),
                pitch=math.degrees(self.pitch),
                yaw=math.degrees(self.yaw),
                timestamp=time.time()
            )
    
    def reset(self):
        with self.lock:
            self.roll = 0.0
            self.pitch = 0.0
            self.yaw = 0.0

_imu_processor = None

def get_imu_processor(sample_rate: float = 100.0) -> IMUProcessor:
    global _imu_processor
    if _imu_processor is None:
        _imu_processor = IMUProcessor(sample_rate)
    return _imu_processor