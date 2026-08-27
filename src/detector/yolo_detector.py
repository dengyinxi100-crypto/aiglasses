from ultralytics import YOLO
import cv2
import time
from datetime import datetime
from ..utils.color_detector import ColorDetector
from ..utils.tts_engine import tts_speak
from ..utils.entity_tracker import (
    is_same_entity,
    generate_summary_text,
    CLASS_CONFIG,
    COLOR_CN_MAP
)

class YoloDetector:
    def __init__(self, model_path, config=None):
        self.model_path = model_path
        self.config = config or {}
        self.model = None
        self.color_detector = ColorDetector()
        self._init_model()
        
    def _init_model(self):
        try:
            self.model = YOLO(self.model_path)
            print(f"✅ YOLO模型加载成功：{self.model_path}")
        except Exception as e:
            print(f"❌ 模型加载失败：{e}")
            raise

    def detect(self, source=0, show=False, conf=0.5, imgsz=640, device=0, 
               broadcast_interval=5, frame_skip=1):
        
        params = {
            "source": source,
            "show": show,
            "stream": True,
            "conf": conf,
            "imgsz": imgsz,
            "device": device,
            "verbose": False
        }

        final_entities = []
        temp_entities = []
        frame_counter = 0
        last_broadcast_time = time.time()
        start_time = time.time()
        start_time_str = datetime.fromtimestamp(start_time).strftime("%Y-%m-%d %H:%M:%S")

        print("\n" + "="*60)
        print("=== 导盲设备检测程序启动 ===")
        print(f"启动时间：{start_time_str}")
        print(f"摄像头索引：{source}")
        print(f"播报间隔：{broadcast_interval}秒，按 'q' 停止")
        print("="*60 + "\n")

        try:
            for result in self.model.predict(**params):
                frame_counter += 1
                if frame_counter % (frame_skip + 1) != 0:
                    continue

                frame = result.orig_img
                img_height, img_width = frame.shape[:2]

                for box in result.boxes:
                    cls_idx = int(box.cls)
                    cls_name = result.names[cls_idx]
                    confidence = box.conf[0].item()
                    
                    if confidence < conf or cls_name not in CLASS_CONFIG:
                        continue

                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    target_box = (max(0, x1), max(0, y1), min(img_width, x2), min(img_height, y2))

                    target_color = "Unknown" if cls_name == "person" else \
                        self.color_detector.get_dominant_color(frame[target_box[1]:target_box[3], target_box[0]:target_box[2]])

                    if not is_same_entity(target_box, cls_name, target_color, final_entities):
                        final_entities.append((cls_name, target_color, target_box))
                        temp_entities.append((cls_name, target_color, target_box))
                        cn_cls = CLASS_CONFIG[cls_name][0]
                        print(f"📌 检测到新实体：{COLOR_CN_MAP[target_color]}{cn_cls}（置信度：{confidence:.2f}）")

                    label = f"{cls_name} | {target_color} | conf: {confidence:.2f}"
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
                    cv2.rectangle(frame, (x1, y1-label_h-5), (x1+label_w, y1), (0,0,0), -1)
                    cv2.putText(frame, label, (x1, y1-2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,255), 1)

                current_time = time.time()
                if current_time - last_broadcast_time >= broadcast_interval:
                    if temp_entities:
                        summary_text = generate_summary_text(temp_entities)
                        tts_speak(summary_text)
                        temp_entities.clear()
                    last_broadcast_time = current_time

                cv2.imshow("目标检测帧", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("\n🛑 用户停止程序，处理剩余实体...")
                    break

        except Exception as e:
            print(f"\n❌ 程序错误：{e}")
        finally:
            if temp_entities:
                print("\n📢 兜底播报：")
                tts_speak(generate_summary_text(temp_entities))

            cv2.destroyAllWindows()
            print("\n✅ 资源已释放，程序退出")

            end_time = time.time()
            print("\n" + "="*60)
            print(f"运行时长：{round(end_time - start_time, 2)}秒")
            print(f"累计检测实体数：{len(final_entities)}个")
            print("="*60)

        return final_entities