"""
超声波避障检测模块
参考 iterations/11.新增超声波决策（模拟信号）.py
支持真实硬件（树莓派 GPIO）和模拟信号两种模式
"""
import threading
import time


class UltrasonicSensor:
    """超声波传感器 - 自动检测可用硬件"""

    def __init__(self):
        self.distance = 5.0
        self.lock = threading.Lock()
        self.running = True
        self.history = []
        self.hw_mode = "simulation"
        self.hw_device = None

        try:
            import RPi.GPIO as GPIO
            GPIO.setmode(GPIO.BCM)
            self._init_hardware(GPIO)
            self.hw_mode = "raspberry_pi"
            self.hw_device = GPIO
            self.thread = threading.Thread(target=self._read_hw_thread, daemon=True)
        except (ImportError, RuntimeError):
            self.thread = threading.Thread(target=self._simulate_thread, daemon=True)

        self.thread.start()

    def _init_hardware(self, GPIO):
        GPIO.setup(23, GPIO.OUT)
        GPIO.setup(24, GPIO.IN)

    def _read_hw_thread(self):
        GPIO = self.hw_device
        while self.running:
            try:
                GPIO.output(23, False)
                time.sleep(0.000002)
                GPIO.output(23, True)
                time.sleep(0.00001)
                GPIO.output(23, False)

                start = time.time()
                stop = time.time()
                timeout = time.time() + 0.04
                while GPIO.input(24) == 0 and time.time() < timeout:
                    start = time.time()
                while GPIO.input(24) == 1 and time.time() < timeout:
                    stop = time.time()

                elapsed = stop - start
                distance = (elapsed * 34300) / 2

                self.history.append(distance)
                if len(self.history) > 3:
                    self.history.pop(0)
                avg = sum(self.history) / len(self.history)
                with self.lock:
                    self.distance = avg if 0.02 <= avg <= 4.0 else self.distance
            except Exception:
                pass
            time.sleep(0.06)

    def _simulate_thread(self):
        import random
        while self.running:
            try:
                base = random.uniform(1.0, 3.0)
                fluctuation = random.uniform(-0.3, 0.3)
                simulated = max(0.1, min(4.0, base + fluctuation))
                self.history.append(simulated)
                if len(self.history) > 3:
                    self.history.pop(0)
                avg = sum(self.history) / len(self.history)
                with self.lock:
                    self.distance = avg
                time.sleep(0.1)
            except Exception:
                time.sleep(0.1)

    def get_distance(self) -> float:
        with self.lock:
            return self.distance

    def stop(self):
        self.running = False
        if self.hw_mode == "raspberry_pi":
            try:
                self.hw_device.cleanup()
            except Exception:
                pass

    @property
    def is_simulation(self) -> bool:
        return self.hw_mode == "simulation"


class UltrasonicDetector:
    """超声波避障检测器"""

    def __init__(self, danger_threshold: float = 0.5,
                 warning_threshold: float = 1.0,
                 caution_threshold: float = 2.0):
        self.sensor = UltrasonicSensor()
        self.danger_threshold = danger_threshold
        self.warning_threshold = warning_threshold
        self.caution_threshold = caution_threshold
        self.baseline = 5.0
        self.baseline_count = 0

    def calibrate_baseline(self, samples: int = 20):
        total = 0.0
        for _ in range(samples):
            total += self.sensor.get_distance()
            time.sleep(0.05)
        self.baseline = total / samples
        print(f"[ULTRASONIC] 基线校准完成: {self.baseline:.2f}m")

    def detect(self) -> dict:
        distance = self.sensor.get_distance()
        if distance < self.danger_threshold:
            level = "danger"
            message = "前方障碍物距离过近，请立即停止"
        elif distance < self.warning_threshold:
            level = "warning"
            message = f"前方{distance:.1f}米有障碍物，请小心避让"
        elif distance < self.caution_threshold:
            level = "caution"
            message = f"前方{distance:.1f}米有障碍物，请注意"
        else:
            level = "safe"
            message = ""

        return {
            "distance": distance,
            "level": level,
            "message": message,
        }

    def stop(self):
        self.sensor.stop()


_ultrasonic_instance = None

def get_ultrasonic_detector() -> UltrasonicDetector:
    global _ultrasonic_instance
    if _ultrasonic_instance is None:
        _ultrasonic_instance = UltrasonicDetector()
    return _ultrasonic_instance
