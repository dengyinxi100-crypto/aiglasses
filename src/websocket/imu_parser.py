import struct
from typing import Optional
from ..utils.imu_processor import IMUData, IMUProcessor, get_imu_processor

class IMUParser:
    def __init__(self):
        self.imu_processor = get_imu_processor()
        self.buffer = bytearray()
        
    def parse_frame(self, data: bytes) -> Optional[IMUData]:
        self.buffer.extend(data)
        
        while len(self.buffer) >= 4:
            try:
                idx = self.buffer.index(b'\xAA\xBB')
            except ValueError:
                self.buffer.clear()
                return None
            
            if len(self.buffer) < idx + 3:
                return None
            
            payload_len = self.buffer[idx + 2]
            frame_len = idx + 3 + payload_len + 2
            
            if len(self.buffer) < frame_len:
                return None
            
            frame = self.buffer[idx:frame_len]
            self.buffer = self.buffer[frame_len:]
            
            payload = frame[3:-2]
            expected_checksum = struct.unpack('<H', frame[-2:])[0]
            actual_checksum = sum(payload) & 0xFFFF
            
            if actual_checksum != expected_checksum:
                continue
            
            if len(payload) == 24:
                ax, ay, az, gx, gy, gz = struct.unpack('<ffffff', payload)
                return IMUData(
                    ax=ax,
                    ay=ay,
                    az=az,
                    gx=gx,
                    gy=gy,
                    gz=gz
                )
        
        return None
    
    def process_data(self, data: bytes):
        imu_data = self.parse_frame(data)
        if imu_data:
            return self.imu_processor.update(imu_data)
        return None
    
    def start_calibration(self):
        self.imu_processor.calibrate()
    
    def get_orientation(self):
        return self.imu_processor.get_orientation()

_imu_parser = None

def get_imu_parser() -> IMUParser:
    global _imu_parser
    if _imu_parser is None:
        _imu_parser = IMUParser()
    return _imu_parser