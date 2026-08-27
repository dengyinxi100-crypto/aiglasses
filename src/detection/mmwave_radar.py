import serial
import time
import threading
import struct
from typing import Optional, Tuple, List
from dataclasses import dataclass
from collections import deque

@dataclass
class RadarPoint:
    distance: float
    angle: float
    velocity: float
    confidence: int

@dataclass
class RadarFrame:
    timestamp: float
    points: List[RadarPoint]
    target_count: int

class MMWaveRadar:
    def __init__(self, port: str = "COM3", baud_rate: int = 115200):
        self.port = port
        self.baud_rate = baud_rate
        self.ser = None
        self.running = False
        self.thread = None
        self.data_queue = deque(maxlen=30)
        self.lock = threading.Lock()
        self.max_distance = 15.0
        self.min_distance = 0.3
        self.field_of_view = 120
        
    def connect(self) -> bool:
        try:
            self.ser = serial.Serial(
                port=self.port,
                baudrate=self.baud_rate,
                timeout=1.0,
                parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_1,
                bytesize=serial.EIGHTBITS
            )
            return True
        except Exception:
            return False
    
    def disconnect(self):
        self.running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=2.0)
        if self.ser:
            self.ser.close()
    
    def _parse_frame(self, raw_data: bytes) -> Optional[RadarFrame]:
        try:
            if len(raw_data) < 5:
                return None
            if raw_data[0:2] != b'\xAA\xBB':
                return None
            target_count = raw_data[2]
            frame_size = 5 + target_count * 12
            if len(raw_data) < frame_size:
                return None
            points = []
            offset = 3
            for i in range(target_count):
                distance = struct.unpack('<f', raw_data[offset:offset+4])[0]
                angle = struct.unpack('<f', raw_data[offset+4:offset+8])[0]
                velocity = struct.unpack('<h', raw_data[offset+8:offset+10])[0] / 100.0
                confidence = raw_data[offset+10]
                offset += 12
                if self.min_distance < distance < self.max_distance:
                    points.append(RadarPoint(
                        distance=distance,
                        angle=angle,
                        velocity=velocity,
                        confidence=confidence
                    ))
            return RadarFrame(
                timestamp=time.time(),
                points=points,
                target_count=len(points)
            )
        except Exception:
            return None
    
    def _read_thread(self):
        buffer = bytearray()
        while self.running:
            try:
                if self.ser and self.ser.in_waiting > 0:
                    data = self.ser.read(self.ser.in_waiting)
                    buffer.extend(data)
                    while len(buffer) >= 5:
                        try:
                            idx = buffer.index(b'\xAA\xBB')
                        except ValueError:
                            buffer.clear()
                            break
                        if len(buffer) < idx + 3:
                            break
                        target_count = buffer[idx + 2]
                        frame_size = idx + 5 + target_count * 12
                        if len(buffer) >= frame_size:
                            frame_data = buffer[idx:frame_size]
                            frame = self._parse_frame(frame_data)
                            if frame:
                                with self.lock:
                                    self.data_queue.append(frame)
                            buffer = buffer[frame_size:]
                        else:
                            break
                else:
                    time.sleep(0.001)
            except Exception:
                break
    
    def start(self):
        if not self.ser:
            if not self.connect():
                return False
        self.running = True
        self.thread = threading.Thread(target=self._read_thread, daemon=True)
        self.thread.start()
        return True
    
    def get_latest_frame(self) -> Optional[RadarFrame]:
        with self.lock:
            if self.data_queue:
                return self.data_queue[-1]
        return None
    
    def get_obstacle_warning(self, threshold: float = 3.0) -> Optional[Tuple[float, float]]:
        frame = self.get_latest_frame()
        if not frame or not frame.points:
            return None
        nearest_point = min(frame.points, key=lambda p: p.distance)
        if nearest_point.distance < threshold and nearest_point.confidence > 50:
            return (nearest_point.distance, nearest_point.angle)
        return None

_radar_instance = None

def get_radar(port: str = "COM3") -> MMWaveRadar:
    global _radar_instance
    if _radar_instance is None:
        _radar_instance = MMWaveRadar(port=port)
    return _radar_instance