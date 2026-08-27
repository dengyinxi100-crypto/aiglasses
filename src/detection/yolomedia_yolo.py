# -*- coding: utf-8 -*-
"""
YOLOv8 单类分割 + YOLOv8 Pose 手部关键点检测 + 光流追踪（多边形）
本版本不依赖 MediaPipe，使用 YOLOv8 Pose 进行手部关键点检测
"""

import os
import time
import threading
import math
import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics.utils.plotting import Colors
from ..utils.bridge_io import push_raw_jpeg, wait_raw_bgr
from ..utils import bridge_io
import pygame

from ..audio.audio_player import play_audio_threadsafe
PERF_DEBUG = False
HAND_FPS_DIV = 1

FRONTEND_COLORS = {
    "text": (230, 237, 243),
    "muted": (159, 176, 195),
    "ok": (126, 231, 135),
    "err": (128, 128, 255),
    "accent": (251, 218, 97),
}

CURRENT_COMMAND_TEXT = "—"

_UI_LINE = 0
_UI_H = 0
_UI_TR_LINE = 0
_UI_TOP_MARGIN = 12
_UI_RIGHT_MARGIN = 12
UNIFIED_FONT_PX = 12

def ui_reset_overlay(img_h: int):
    global _UI_LINE, _UI_H, _UI_TR_LINE
    _UI_LINE = 0
    _UI_TR_LINE = 0
    _UI_H = int(img_h)

def _ui_next_y_top(font_size: int) -> int:
    global _UI_TR_LINE
    line_gap = max(4, int(font_size * 0.25))
    y_top = _UI_TOP_MARGIN + (_UI_TR_LINE * (font_size + line_gap))
    _UI_TR_LINE += 1
    return y_top

def set_current_command(text: str):
    global CURRENT_COMMAND_TEXT
    try:
        CURRENT_COMMAND_TEXT = str(text) if text else "—"
    except Exception:
        CURRENT_COMMAND_TEXT = "—"

def draw_command_pill(img_bgr: np.ndarray, label: str):
    text_prefix = "当前指令："
    full_text = f"{text_prefix}{label if label else '—'}"
    draw_text_cn(img_bgr, full_text, (0, 0), font_size=UNIFIED_FONT_PX, color=(255,255,255), ui_hint=True)

try:
    from .yoloe_backend import YoloEBackend
    _YOLOE_READY = True
except Exception as e:
    _YOLOE_READY = False
    print(f"[DETECTOR] YOLOE backend not ready: {e}", flush=True)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
YOLO_MODEL_PATH = os.path.join(BASE_DIR, 'model', 'shoppingbest5.pt')
_CANDIDATES = ['shoppingbest5.pt', 'yolo11s-seg.pt', 'yolo11s.pt', 'yolov8n-seg.pt', 'yolov8n.pt']
for _c in _CANDIDATES:
    _p = os.path.join(BASE_DIR, 'model', _c)
    if os.path.exists(_p):
        YOLO_MODEL_PATH = _p
        break
YOLO_POSE_MODEL_PATH = os.path.join(BASE_DIR, 'model', 'yolov8n-pose.pt')

CAM_INDEX = 0
INPUT_W, INPUT_H = 600, 480

STROKE_WIDTH = 5
MASK_ALPHA = 0.45
CONF_THRESHOLD = 0.20

PROMPT_NAME = "AD_milk"
PROMPT_STRICT = True

ALIGN_LOOSE_PCT = 0.12

RATIO_IDEAL = 1.0
RATIO_TOL = 0.25

TTS_INTERVAL_SEC = 1.0
ENABLE_TTS = True

LK_PARAMS = dict(winSize=(21, 21),
                 maxLevel=3,
                 criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 12, 0.03))
FEATURE_PARAMS = dict(maxCorners=600,
                      qualityLevel=0.001,
                      minDistance=5,
                      blockSize=7)

INNER_OFFSET_PX_LOCK = 5
EDGE_DILATE_PX = 2
PERI_MONITOR_PX = 40
PERI_CHECK_EVERY = 5

CONTOUR_EPSILON_FACTOR = 0.002
TRACK_EPSILON_FACTOR = 0.003

YOLO_CORRECTION_IOU_THRESHOLD = 0.2
YOLO_CORRECTION_CONF_THRESHOLD = 0.15

AUDIO_DIR = os.path.join(BASE_DIR, 'assets', 'music')
AUDIO_FILES = {
    "向上": os.path.join(AUDIO_DIR, "up.wav"),
    "向下": os.path.join(AUDIO_DIR, "down.wav"),
    "向左": os.path.join(AUDIO_DIR, "left.wav"),
    "向右": os.path.join(AUDIO_DIR, "right.wav"),
    "向前": os.path.join(AUDIO_DIR, "forward.wav"),
    "后退": os.path.join(AUDIO_DIR, "backward.wav"),
    "OK": os.path.join(AUDIO_DIR, "ok.wav"),
}
GUIDANCE_INTERVAL_SEC = 1.5

pygame.mixer.init()

WINDOW = "YOLO Seg + Flow Polygon (YOLO Pose)"

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20)
]

def draw_hands_mono(img_bgr, keypoints, W, H, color=(0, 255, 255), r=2, t=2):
    if keypoints is None or len(keypoints) == 0:
        return
    
    for i in range(len(keypoints)):
        x, y, conf = keypoints[i]
        if conf > 0.5:
            x_pixel = int(x * W)
            y_pixel = int(y * H)
            cv2.circle(img_bgr, (x_pixel, y_pixel), r, color, -1)
    
    for connection in HAND_CONNECTIONS:
        i, j = connection
        if i < len(keypoints) and j < len(keypoints):
            x1, y1, conf1 = keypoints[i]
            x2, y2, conf2 = keypoints[j]
            if conf1 > 0.5 and conf2 > 0.5:
                x1_pixel = int(x1 * W)
                y1_pixel = int(y1 * H)
                x2_pixel = int(x2 * W)
                y2_pixel = int(y2 * H)
                cv2.line(img_bgr, (x1_pixel, y1_pixel), (x2_pixel, y2_pixel), color, t)

def norm_name(s: str) -> str:
    return "".join(str(s).lower().split())

class Speaker:
    def __init__(self, enable=True):
        self.enable = enable
        self._engine = None
        self._lock = threading.Lock()
        if enable:
            try:
                import pyttsx3
                self._engine = pyttsx3.init()
                self._engine.setProperty('rate', 190)
                self._engine.setProperty('volume', 1.0)
            except Exception:
                self._engine = None
                self.enable = False

    def say_async(self, text: str):
        if not self.enable or not text:
            return
        def _run():
            try:
                with self._lock:
                    self._engine.stop()
                    self._engine.say(text)
                    self._engine.iterate()
                    t0 = time.time()
                    while self._engine.isBusy() and (time.time() - t0) < 1.2:
                        self._engine.iterate()
                        time.sleep(0.01)
            except Exception:
                pass
        threading.Thread(target=_run, daemon=True).start()

_PIL_OK = False
_FONT_PATH = None
def _init_font():
    global _PIL_OK, _FONT_PATH
    try:
        from PIL import ImageFont
        _PIL_OK = True
    except Exception:
        _PIL_OK = False
        return
    candidates = [
        r"C:\\Windows\\Fonts\\msyh.ttc",
        r"C:\\Windows\\Fonts\\msyh.ttf",
        r"C:\\Windows\\Fonts\\simhei.ttf",
        r"C:\\Windows\\Fonts\\simfang.ttf",
        r"C:\\Windows\\Fonts\\simsun.ttc",
        r"C:\\Windows\\Fonts\\simsunb.ttf",
    ]
    for p in candidates:
        if os.path.exists(p):
            _FONT_PATH = p
            return
    _PIL_OK = False
_init_font()

def draw_text_cn(img_bgr, text, xy, font_size=20, color=(255,255,255), stroke=None, ui_hint=True):
    color = (255, 255, 255)
    font_size = int(UNIFIED_FONT_PX)

    H, W = img_bgr.shape[:2]
    y_top = _ui_next_y_top(font_size) if ui_hint else _ui_next_y_top(font_size)
    tw = th = 0
    font_obj = None

    if _PIL_OK and _FONT_PATH:
        try:
            from PIL import Image, ImageDraw, ImageFont
            font_obj = ImageFont.truetype(_FONT_PATH, font_size)
            bbox = ImageDraw.Draw(Image.new('RGB', (1,1))).textbbox((0,0), text, font=font_obj)
            tw = max(1, bbox[2] - bbox[0])
            th = max(1, bbox[3] - bbox[1])
        except Exception:
            pass
    if _PIL_OK and _FONT_PATH and font_obj is not None:
        try:
            from PIL import Image, ImageDraw
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(img_rgb)
            draw = ImageDraw.Draw(pil_img)
            x = max(8, W - _UI_RIGHT_MARGIN - tw)
            y = y_top
            draw.text((x, y), text, fill=(255,255,255), font=font_obj)
            img_bgr[:] = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)
            return
        except Exception:
            pass
    if tw <= 0 or th <= 0:
        scale = font_size/24.0
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    x = max(8, W - _UI_RIGHT_MARGIN - int(tw))
    y_baseline = int(y_top + th)
    cv2.putText(img_bgr, text, (x, y_baseline), cv2.FONT_HERSHEY_SIMPLEX, font_size/24.0, color, 2, cv2.LINE_AA)

def clamp01(x): return max(0.0, min(1.0, x))

def draw_progress_bars(vis, align_score, range_score):
    H, W = vis.shape[:2]
    bar_w = int(W * 0.28)
    bar_h = 12
    gap = 8
    x0 = 12
    y0 = H - 2*bar_h - gap - 12
    cv2.rectangle(vis, (x0, y0), (x0 + bar_w, y0 + bar_h), (50, 50, 50), -1)
    cv2.rectangle(vis, (x0, y0 + bar_h + gap), (x0 + bar_w, y0 + 2*bar_h + gap), (50, 50, 50), -1)
    cv2.rectangle(vis, (x0, y0), (x0 + int(bar_w * clamp01(align_score)), y0 + bar_h), (0, 220, 0), -1)
    cv2.rectangle(vis, (x0, y0 + bar_h + gap), (x0 + int(bar_w * clamp01(range_score)), y0 + 2*bar_h + gap), (0, 180, 255), -1)
    draw_text_cn(vis, "对齐",       (x0, y0 - 18),                 font_size=18, color=(180,180,180))
    draw_text_cn(vis, "距离(≈1)",   (x0, y0 + bar_h + gap - 18),   font_size=18, color=(180,180,180))

def polygon_center_and_area(poly):
    if poly is None or len(poly) < 3:
        return None, 0.0
    poly = np.array(poly, dtype=np.float32)
    M = cv2.moments(poly)
    if abs(M["m00"]) < 1e-6:
        c = np.mean(poly, axis=0)
        return (float(c[0]), float(c[1])), 0.0
    cx = float(M["m10"] / M["m00"])
    cy = float(M["m01"] / M["m00"])
    area = float(cv2.contourArea(poly.astype(np.int32)))
    return (cx, cy), area

def hand_bbox_and_area(keypoints, W, H):
    if keypoints is None or len(keypoints) == 0:
        return None, 0.0
    xs = [int(p[0] * W) for p in keypoints if p[2] > 0.5]
    ys = [int(p[1] * H) for p in keypoints if p[2] > 0.5]
    if not xs or not ys:
        return None, 0.0
    x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
    w = max(1, x1 - x0)
    h = max(1, y1 - y0)
    area = float(w * h)
    return (x0, y0, w, h), area

THUMB_INDEX_CLOSE = 0.34
FINGERTIP_NEAR = 0.44
MIN_CURLED_COUNT = 1

def detect_grasp(keypoints, W, H):
    box, _ = hand_bbox_and_area(keypoints, W, H)
    if not box:
        return False, 0.0
    x0, y0, w0, h0 = box
    hand_diag = float(np.hypot(w0, h0)) + 1e-6
    
    palm_idx = [0, 5, 9, 13, 17]
    valid_palm = [i for i in palm_idx if i < len(keypoints) and keypoints[i][2] > 0.5]
    if len(valid_palm) < 3:
        return False, 0.0
    
    px = np.mean([keypoints[i][0] * W for i in valid_palm])
    py = np.mean([keypoints[i][1] * H for i in valid_palm])
    palm = np.array([px, py], dtype=np.float32)
    
    if 4 >= len(keypoints) or keypoints[4][2] < 0.5:
        return False, 0.0
    t4 = np.array([keypoints[4][0] * W, keypoints[4][1] * H], dtype=np.float32)
    
    if 8 >= len(keypoints) or keypoints[8][2] < 0.5:
        return False, 0.0
    t8 = np.array([keypoints[8][0] * W, keypoints[8][1] * H], dtype=np.float32)
    
    thumb_index_dist = float(np.linalg.norm(t4 - t8)) / hand_diag
    
    tips = [12, 16, 20]
    dists = []
    for i in tips:
        if i < len(keypoints) and keypoints[i][2] > 0.5:
            ti = np.array([keypoints[i][0] * W, keypoints[i][1] * H], dtype=np.float32)
            dists.append(float(np.linalg.norm(ti - palm)) / hand_diag)
    
    curled_cnt = sum(1 for d in dists if d < FINGERTIP_NEAR)
    cond1 = (thumb_index_dist < THUMB_INDEX_CLOSE)
    cond2 = (curled_cnt >= MIN_CURLED_COUNT)
    score = 0.5 * (1.0 - min(thumb_index_dist / THUMB_INDEX_CLOSE, 1.0)) + \
            0.5 * min(curled_cnt / 3.0, 1.0)
    return (cond1 and cond2), score

def inner_offset_edge(mask_bin, offset_px=5, edge_dilate_px=2):
    if offset_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*offset_px+1, 2*offset_px+1))
        eroded = cv2.erode(mask_bin.astype(np.uint8), k, iterations=1)
    else:
        eroded = mask_bin.astype(np.uint8)
    edges = cv2.Canny(eroded*255, 50, 150)
    if edge_dilate_px > 0:
        k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*edge_dilate_px+1, 2*edge_dilate_px+1))
        edges = cv2.dilate(edges, k2, iterations=1)
    return edges

def find_best_mask(frame_bgr, yolo, W, H, target_cls_id, conf_thr=0.10, roi_rect=None):
    results = yolo(frame_bgr, verbose=False)
    best_mask = None
    best_score = 0.0
    if results and results[0].masks is not None:
        r0 = results[0]
        for mask_t, conf_t, cls_t in zip(r0.masks.data, r0.boxes.conf, r0.boxes.cls):
            cls_id = int(cls_t.item())
            conf_value = float(conf_t.item())
            if target_cls_id is not None and cls_id != target_cls_id:
                continue
            if conf_value < conf_thr:
                continue
            mask_np = mask_t.detach().cpu().numpy()
            mask_rz = cv2.resize(mask_np, (W, H), interpolation=cv2.INTER_LINEAR)
            mask_bin = (mask_rz > 0.5).astype(np.uint8)

            if roi_rect is not None:
                x0, y0, x1, y1 = roi_rect
                x0, y0 = max(0, x0), max(0, y0)
                x1, y1 = min(W-1, x1), min(H-1, y1)
                roi = np.zeros_like(mask_bin, dtype=np.uint8)
                roi[y0:y1+1, x0:x1+1] = 1
                overlap = (mask_bin & roi).sum()
                score = float(overlap)
            else:
                score = float(mask_bin.sum())

            if score > best_score:
                best_score = score
                best_mask = mask_bin
    return best_mask

def draw_measure_arrow(img, p1, p2, txt=None):
    p1 = (int(p1[0]), int(p1[1]))
    p2 = (int(p2[0]), int(p2[1]))
    def end_cap(pt, size=8, color=(255,255,255), t=1):
        x, y = pt
        cv2.line(img, (x - size, y), (x + size, y), color, t, cv2.LINE_AA)
        cv2.line(img, (x, y - size), (x, y + size), color, t, cv2.LINE_AA)
    end_cap(p1, size=7, color=(255,255,255), t=1)
    end_cap(p2, size=7, color=(255,255,255), t=1)
    cv2.arrowedLine(img, p1, p2, (255,255,255), 2, cv2.LINE_AA, tipLength=0.18)
    if txt is None:
        d = int(np.hypot(p2[0]-p1[0], p2[1]-p1[1]))
        txt = f"{d}px"
    mid = ((p1[0]+p2[0])//2, (p1[1]+p2[1])//2)
    font = cv2.FONT_HERSHEY_SIMPLEX
    fs, th = 0.6, 2
    (tw, th_text), _ = cv2.getTextSize(txt, font, fs, th)
    pad = 4
    x0 = mid[0] - tw//2 - pad
    y0 = mid[1] - th_text - 6
    x1 = mid[0] + tw//2 + pad
    y1 = mid[1] + 6
    cv2.rectangle(img, (x0, y0), (x1, y1), (32,32,32), -1)
    cv2.putText(img, txt, (x0+pad, y1-6), font, fs, (255,255,255), th, cv2.LINE_AA)

def draw_dashed_line(img, pt1, pt2, color=(255, 255, 255), thickness=2, dash_length=10, gap_length=5):
    pt1 = np.array(pt1, dtype=np.float32)
    pt2 = np.array(pt2, dtype=np.float32)
    line_vec = pt2 - pt1
    line_len = np.linalg.norm(line_vec)
    if line_len < 1:
        return
    
    line_vec = line_vec / line_len
    
    current_pos = 0
    while current_pos < line_len:
        start_pos = current_pos
        end_pos = min(current_pos + dash_length, line_len)
        
        start_pt = pt1 + line_vec * start_pos
        end_pt = pt1 + line_vec * end_pos
        
        cv2.line(img, tuple(start_pt.astype(int)), tuple(end_pt.astype(int)), color, thickness)
        
        current_pos += dash_length + gap_length

def draw_hand_contour(img, keypoints, W, H, color=(255, 255, 255), thickness=1):
    points = []
    for lm in keypoints:
        if lm[2] > 0.5:
            x = int(lm[0] * W)
            y = int(lm[1] * H)
            points.append([x, y])
    
    if len(points) > 3:
        points = np.array(points, dtype=np.int32)
        hull = cv2.convexHull(points)
        cv2.polylines(img, [hull], True, color, thickness)

def check_hand_object_contact(hand_box, poly, overlap_threshold=0.15):
    if hand_box is None or poly is None or len(poly) < 3:
        return False, 0.0
    
    hx, hy, hw, hh = hand_box
    hand_rect = np.array([
        [hx, hy],
        [hx + hw, hy],
        [hx + hw, hy + hh],
        [hx, hy + hh]
    ], dtype=np.int32)
    
    H = int(max(hy + hh, np.max(poly[:, 1])) + 10)
    W = int(max(hx + hw, np.max(poly[:, 0])) + 10)
    
    hand_mask = np.zeros((H, W), dtype=np.uint8)
    cv2.fillPoly(hand_mask, [hand_rect], 1)
    
    obj_mask = np.zeros((H, W), dtype=np.uint8)
    cv2.fillPoly(obj_mask, [poly.astype(np.int32)], 1)
    
    intersection = np.logical_and(hand_mask, obj_mask).sum()
    hand_area = hand_mask.sum()
    
    overlap_ratio = intersection / max(1.0, hand_area)
    
    return overlap_ratio > overlap_threshold, overlap_ratio

def get_guidance_direction(hand_center, object_center, hand_area, object_area, hand_box=None, poly=None):
    if hand_center is None or object_center is None:
        return None, None
    
    is_touching = False
    overlap_ratio = 0.0
    if hand_box is not None and poly is not None:
        is_touching, overlap_ratio = check_hand_object_contact(hand_box, poly, overlap_threshold=0.1)
    
    hx, hy = hand_center
    ox, oy = object_center
    
    dx = ox - hx
    dy = oy - hy
    
    if is_touching:
        return "向前", f"接触度: {overlap_ratio:.1%}"
    
    h_threshold = 30
    v_threshold = 30
    
    h_dir = None
    v_dir = None
    
    if abs(dx) > h_threshold:
        h_dir = "向右" if dx > 0 else "向左"
    
    if abs(dy) > v_threshold:
        v_dir = "向下" if dy > 0 else "向上"
    
    if abs(dx) > abs(dy) and h_dir:
        return h_dir, v_dir
    elif v_dir:
        return v_dir, h_dir
    else:
        distance = np.sqrt(dx**2 + dy**2)
        if distance < 50:
            return "向前", "请缓慢靠近"
        else:
            return "保持", None

def play_guidance_audio(direction):
    play_audio_threadsafe(direction)
    try:
        if isinstance(direction, str) and direction.strip():
            set_current_command(direction.strip())
    except Exception:
        pass

def get_center_guidance(object_center, frame_center, threshold=30):
    if object_center is None:
        return None, False
    
    ox, oy = object_center
    cx, cy = frame_center
    
    dx = cx - ox
    dy = cy - oy
    
    distance = np.sqrt(dx**2 + dy**2)
    if distance < threshold:
        return "已居中", True
    
    if abs(dx) > abs(dy):
        return "向左" if dx > 0 else "向右", False
    else:
        return "向上" if dy > 0 else "向下", False

def main(headless: bool = False, prompt_name: str = None, stop_event=None):
    try:
        import cv2
        cv2.setUseOptimized(True)
        cv2.setNumThreads(2)
    except Exception:
        pass

    global PROMPT_NAME
    if prompt_name:
        PROMPT_NAME = prompt_name
        print(f"[YOLOMEDIA] Using dynamic prompt: {PROMPT_NAME}")
    
    speaker = Speaker(ENABLE_TTS)
    last_tts_ts = 0.0
    MODE = "SEGMENT"
    colors = Colors()

    FRAME_IDX = 0
    last_mask = None
    flow_mask = None
    flow_grace = 0
    last_seen_ts = 0.0
    locked_id = None
    REDETECT_EVERY = 5
    FLOW_GRACE_MAX = 8
    IOU_MIN_KEEP = 0.20

    print("[INIT] 加载 YOLO 模型...")
    use_yoloe = False
    yoloe_backend = None
    if _YOLOE_READY:
        try:
            yoloe_backend = YoloEBackend()
            yoloe_backend.set_text_classes([PROMPT_NAME])
            use_yoloe = True
            print(f"[DETECTOR] YOLOE text-prompt backend enabled for: {PROMPT_NAME}", flush=True)
        except Exception as e:
            print(f"[DETECTOR] YOLOE init failed: {e}", flush=True)
    else:
        print("[DETECTOR] YOLOE backend not ready (import failed)", flush=True)

    if use_yoloe:
        id_to_name = {0: PROMPT_NAME}
        name_to_id = {norm_name(PROMPT_NAME): 0}
        target_cls_id = 0
    else:
        id_to_name = {}
        name_to_id = {}
        target_cls_id = None

    print(f"[CLASS] target id={target_cls_id}, name={id_to_name.get(target_cls_id, 'N/A')}")
    print(f"[阈值] conf >= {CONF_THRESHOLD:.2f}")

    print("[INIT] 初始化 YOLOv8 Pose 手部检测器...")
    pose_model = YOLO(YOLO_POSE_MODEL_PATH)

    W = None
    H = None
    print("[Bridge] 等待 ESP32 画面 ...")

    if not headless:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)

    old_gray = None
    p0 = None
    lock_edge_debug = None
    track_frame_count = 0
    last_poly_box = None

    fps_hist = []
    
    auto_lock_start_time = None
    auto_lock_delay = 1.0
    last_detected_mask = None
    
    flash_start_time = None
    flash_duration = 1.0
    flash_frequency = 1
    flash_mask = None
    flash_color = (0, 255, 255)

    last_guidance_time = 0
    last_guidance_direction = None

    center_guide_mask = None
    center_guide_start = None
    center_threshold = 30
    last_center_guide_time = 0
    center_reached = False

    grasp_tracking_frames = []
    grasp_tracking_duration = 1.0
    grasp_movement_threshold = 10
    grasp_detected = False
    grasp_start_time = None
    
    background_points = None
    old_background_gray = None

    try:
        while True:
            if stop_event and stop_event.is_set():
                print("[YOLOMEDIA] Stop event detected, exiting...")
                break
                
            frame = bridge_io.wait_raw_bgr(timeout_sec=0.5)
            if frame is None:
                if headless:
                    cv2.waitKey(1)
                continue
            
            H, W = frame.shape[:2]
            ui_reset_overlay(H)

            vis = frame.copy()
            t_now = time.time()

            hand_center = None
            hand_area = None
            hand_box = None
            grasp_now = False
            grasp_score = 0.0
            hand_keypoints = None

            if FRAME_IDX % HAND_FPS_DIV == 0:
                pose_results = pose_model(frame, verbose=False)
                if pose_results and len(pose_results) > 0:
                    result = pose_results[0]
                    if result.keypoints is not None and len(result.keypoints) > 0:
                        hand_keypoints = result.keypoints.data[0].cpu().numpy()
                        draw_hands_mono(vis, hand_keypoints, W, H, color=(0, 255, 255), r=2, t=2)
                        draw_hand_contour(vis, hand_keypoints, W, H, color=(255, 255, 255), thickness=1)
                        
                        valid_points = [p for p in hand_keypoints if p[2] > 0.5]
                        if valid_points:
                            xs = [p[0] * W for p in valid_points]
                            ys = [p[1] * H for p in valid_points]
                            hand_center = (float(sum(xs)/len(xs)), float(sum(ys)/len(ys)))
                            hand_box, hand_area = hand_bbox_and_area(hand_keypoints, W, H)
                            grasp_now, grasp_score = detect_grasp(hand_keypoints, W, H)
                            draw_text_cn(vis, f"握持评分: {grasp_score:.2f}", (10, 70), font_size=18, color=(0, 180, 255))

            if MODE == "SEGMENT":
                FRAME_IDX += 1
                candidate_masks = []
                detected_object = False

                if use_yoloe and yoloe_backend is not None:
                    det = yoloe_backend.segment(frame, conf=0.20, iou=0.45, imgsz=640, persist=True)
                    H, W = frame.shape[:2]

                    chosen_idx = None
                    if det["masks"]:
                        if locked_id is not None and det["ids"] and (locked_id in det["ids"]):
                            chosen_idx = det["ids"].index(locked_id)
                        else:
                            areas = [int(m.sum()) for m in det["masks"]]
                            chosen_idx = int(np.argmax(areas))

                    if chosen_idx is not None:
                        m = det["masks"][chosen_idx]
                        if m.shape[:2] != (H, W):
                            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)

                        mask_bin = (m > 0).astype(np.uint8)
                        candidate_masks.append({
                            "mask": mask_bin,
                            "area": int(mask_bin.sum()),
                            "name": PROMPT_NAME,
                            "cls_id": 0,
                            "conf": 0.99,
                        })
                        detected_object = True

                        colored = np.zeros_like(frame, dtype=np.uint8)
                        colored[mask_bin == 1] = (0, 255, 255)
                        vis = cv2.addWeighted(vis, 1.0, colored, MASK_ALPHA, 0)
                        contours, _ = cv2.findContours(mask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                        if contours:
                            largest_contour = max(contours, key=cv2.contourArea)
                            epsilon = CONTOUR_EPSILON_FACTOR * cv2.arcLength(largest_contour, True)
                            smoothed_contour = cv2.approxPolyDP(largest_contour, epsilon, True)
                            cv2.drawContours(vis, [smoothed_contour], -1, (0, 255, 255), STROKE_WIDTH)

                        if det["ids"] and len(det["ids"]) > chosen_idx and det["ids"][chosen_idx] is not None:
                            locked_id = int(det["ids"][chosen_idx])

                else:
                    draw_text_cn(vis, "YOLOE 未就绪，显示原始画面", (10, 100), font_size=22, color=(0, 215, 255))

                if candidate_masks:
                    candidate_masks.sort(key=lambda x: x['area'], reverse=True)
                    largest_mask_info = candidate_masks[0]
                    last_detected_mask = largest_mask_info['mask']
                    
                    contours, _ = cv2.findContours(last_detected_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                    if contours:
                        M = cv2.moments(contours[0])
                        if M["m00"] != 0:
                            cx = int(M["m10"] / M["m00"])
                            cy = int(M["m01"] / M["m00"])
                            cv2.circle(vis, (cx, cy), 8, (0, 255, 0), 2)
                            cv2.circle(vis, (cx, cy), 12, (0, 255, 0), 1)
                            draw_text_cn(vis, "目标", (cx + 15, cy - 5), font_size=16, color=FRONTEND_COLORS["ok"], ui_hint=False)
                    
                    if len(candidate_masks) > 1:
                        draw_text_cn(vis, f"检测到{len(candidate_masks)}个物体，选择最大的（面积: {largest_mask_info['area']}）", 
                                   (10, H - 30), font_size=16, color=(255, 255, 0))
            
                if detected_object and last_detected_mask is not None:
                    if auto_lock_start_time is None:
                        auto_lock_start_time = t_now
                        print(f"[AUTO] 检测到物体，选择最大的（面积: {np.sum(last_detected_mask)}），开始倒计时...")
                    
                    elapsed = t_now - auto_lock_start_time
                    remaining = auto_lock_delay - elapsed
                    
                    if remaining > 0:
                        draw_text_cn(vis, f"检测到物体，{remaining:.1f}秒后自动锁定", (10, 100), font_size=16, color=FRONTEND_COLORS["text"], stroke=(0,0,0))
                        
                        if last_detected_mask is not None:
                            contours, _ = cv2.findContours(last_detected_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                            if contours:
                                largest_contour = max(contours, key=cv2.contourArea)
                                epsilon = CONTOUR_EPSILON_FACTOR * cv2.arcLength(largest_contour, True)
                                smoothed_contour = cv2.approxPolyDP(largest_contour, epsilon, True)
                                
                                progress = 1.0 - (remaining / auto_lock_delay)
                                color_intensity = int(100 + 155 * progress)
                                lock_color = (0, color_intensity, color_intensity)
                                
                                pts = smoothed_contour.reshape(-1, 2)
                                for i in range(len(pts)):
                                    pt1 = tuple(pts[i])
                                    pt2 = tuple(pts[(i + 1) % len(pts)])
                                    draw_dashed_line(vis, pt1, pt2, color=lock_color, thickness=3, 
                                                   dash_length=15, gap_length=8)
                    else:
                        print("[AUTO] 进入闪烁动画模式")
                        MODE = "FLASH"
                        flash_start_time = t_now
                        flash_mask = last_detected_mask.copy()
                        auto_lock_start_time = None
                        play_guidance_audio("检测到物体") 
                else:
                    if auto_lock_start_time is not None:
                        print("[AUTO] 物体丢失，重置倒计时")
                    auto_lock_start_time = None
                    last_detected_mask = None
                    draw_text_cn(vis, "分割中... 等待检测到物体", (10, 100), font_size=16, color=FRONTEND_COLORS["muted"])

            elif MODE == "FLASH":
                if flash_start_time is not None and flash_mask is not None:
                    elapsed = t_now - flash_start_time
                    
                    if elapsed < flash_duration:
                        if elapsed < 0.3:
                            alpha = elapsed / 0.3 * 0.8
                        elif elapsed < 0.7:
                            alpha = 0.8
                        else:
                            alpha = (1.0 - elapsed) / 0.3 * 0.8
                        
                        colored = np.zeros_like(frame, dtype=np.uint8)
                        colored[flash_mask == 1] = flash_color
                        vis = cv2.addWeighted(vis, 1.0 - alpha, colored, alpha, 0)
                        
                        contours, _ = cv2.findContours(flash_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                        if contours:
                            contour_color = tuple(int(c * (0.5 + alpha * 0.5)) for c in flash_color)
                            cv2.drawContours(vis, contours, -1, contour_color, STROKE_WIDTH + 1)
                        
                        draw_text_cn(vis, "正在锁定目标...", (10, 100), font_size=18, color=FRONTEND_COLORS["accent"]) 
                    else:
                        print("[AUTO] 闪烁结束，初始化光流追踪")
                        edge_mask = inner_offset_edge(flash_mask, offset_px=INNER_OFFSET_PX_LOCK, edge_dilate_px=EDGE_DILATE_PX)
                        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                        pts = cv2.goodFeaturesToTrack(gray, mask=edge_mask, **FEATURE_PARAMS)
                        
                        if pts is not None and len(pts) >= 8:
                            p0 = pts
                            old_gray = gray
                            MODE = "CENTER_GUIDE"
                            lock_edge_debug = edge_mask.copy()
                            track_frame_count = 0
                            center_guide_start = t_now
                            center_reached = False
                            flash_start_time = None
                            flash_mask = None
                            last_detected_mask = None
                            print(f"[LOCK] 内边界特征点数={len(p0)} → CENTER_GUIDE")
                        else:
                            print("[LOCK] 内边界特征点不足，返回检测模式")
                            MODE = "SEGMENT"
                            flash_start_time = None
                            flash_mask = None
                            last_detected_mask = None
            
            elif MODE == "CENTER_GUIDE":
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                poly_center = None
                poly_area = 0.0
                
                if old_gray is not None and p0 is not None and len(p0) >= 5:
                    p1, st, err = cv2.calcOpticalFlowPyrLK(old_gray, gray, p0, None, **LK_PARAMS)
                    if p1 is not None and st is not None:
                        good_new = p1[st == 1]
                        if len(good_new) >= 5:
                            p0 = good_new.reshape(-1, 1, 2)
                            hull = cv2.convexHull(good_new.reshape(-1,1,2))
                            poly = hull.reshape(-1, 2)
                            
                            if len(poly) >= 3:
                                H, W = frame.shape[:2]

                                poly_mask = np.zeros((H, W), dtype=np.uint8)
                                cv2.fillPoly(poly_mask, [poly.astype(np.int32)], 1)

                                need_reseed = False
                                new_det_mask = None

                                if use_yoloe and yoloe_backend is not None and (FRAME_IDX % 3 == 0):
                                    if FRAME_IDX % 30 == 0:
                                        print(f"[YOLOE] 实时检测第 {FRAME_IDX} 帧")
                                    det = yoloe_backend.segment(frame, conf=0.20, iou=0.45, imgsz=640, persist=True)
                                    if det["masks"]:
                                        areas = [int(m.sum()) for m in det["masks"]]
                                        j = int(np.argmax(areas))
                                        m = det["masks"][j]
                                        if m.shape[:2] != (H, W):
                                            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
                                        new_det_mask = (m > 0).astype(np.uint8)

                                        inter = np.logical_and(new_det_mask, poly_mask).sum()
                                        union = np.logical_or(new_det_mask, poly_mask).sum() + 1e-6
                                        iou = inter / union

                                        if iou < 0.5:
                                            need_reseed = True
                                            edge_mask = inner_offset_edge(new_det_mask, offset_px=INNER_OFFSET_PX_LOCK, edge_dilate_px=EDGE_DILATE_PX)
                                            gray2 = gray
                                            pts = cv2.goodFeaturesToTrack(gray2, mask=edge_mask, **FEATURE_PARAMS)
                                            if pts is not None and len(pts) >= 8:
                                                p0 = pts
                                                old_gray = gray2
                                                last_mask = new_det_mask.copy()
                                                last_seen_ts = time.time()
                                                flow_grace = 0
                                                print("[RESEED] YOLOE 低 IoU 触发重播种（已更新光流特征点）")

                                if (not need_reseed) and (new_det_mask is not None):
                                    inter = np.logical_and(new_det_mask, poly_mask).sum()
                                    union = np.logical_or(new_det_mask, poly_mask).sum() + 1e-6
                                    iou = inter / union
                                    if iou < 0.95:
                                        poly_mask = ((0.8 * new_det_mask + 0.2 * poly_mask) > 0.5).astype(np.uint8)
                                        last_mask = poly_mask.copy()
                                        contours, _ = cv2.findContours(poly_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                                        if contours:
                                            largest_contour = max(contours, key=cv2.contourArea)
                                            epsilon = TRACK_EPSILON_FACTOR * cv2.arcLength(largest_contour, True)
                                            poly = cv2.approxPolyDP(largest_contour, epsilon, True).reshape(-1, 2)
                                            edge_mask = inner_offset_edge(poly_mask, offset_px=INNER_OFFSET_PX_LOCK, edge_dilate_px=EDGE_DILATE_PX)
                                            pts = cv2.goodFeaturesToTrack(gray, mask=edge_mask, **FEATURE_PARAMS)
                                            if pts is not None and len(pts) >= 5:
                                                p0 = pts

                                cv2.polylines(vis, [poly.astype(np.int32)], isClosed=True, color=(0,255,255), thickness=STROKE_WIDTH)
                                
                                poly_center, poly_area = polygon_center_and_area(poly)
                                
                                if poly_center:
                                    object_center = (int(poly_center[0]), int(poly_center[1]))
                                    
                                    frame_center = (W // 2, H // 2)
                                    
                                    cv2.circle(vis, object_center, 8, (0, 255, 0), -1)
                                    cv2.circle(vis, object_center, 12, (0, 255, 0), 2)
                                    
                                    cv2.line(vis, (frame_center[0] - 20, frame_center[1]), 
                                            (frame_center[0] + 20, frame_center[1]), (255, 255, 255), 2)
                                    cv2.line(vis, (frame_center[0], frame_center[1] - 20), 
                                            (frame_center[0], frame_center[1] + 20), (255, 255, 255), 2)
                                    
                                    draw_dashed_line(vis, object_center, frame_center, 
                                                   color=(255, 255, 0), thickness=2, 
                                                   dash_length=10, gap_length=5)
                                    
                                    direction, is_centered = get_center_guidance(object_center, frame_center, center_threshold)
                                    
                                    if not center_reached:
                                        if is_centered:
                                            center_reached = True
                                            last_center_guide_time = t_now
                                            play_guidance_audio("OK")
                                            try:
                                                bridge_io.send_ui_final("✓ 物品已居中！")
                                            except Exception:
                                                pass
                                            draw_text_cn(vis, "✓ 物品已居中！", (10, 60), font_size=18, color=FRONTEND_COLORS["ok"]) 
                                        else:
                                            msg = f"请将物品移到画面中心: {direction}"
                                            try:
                                                if t_now - last_center_guide_time > GUIDANCE_INTERVAL_SEC:
                                                    bridge_io.send_ui_final(msg)
                                            except Exception:
                                                pass
                                            draw_text_cn(vis, msg, 
                                                       (10, 40), font_size=18, color=FRONTEND_COLORS["text"])
                                            
                                            dx = frame_center[0] - object_center[0]
                                            dy = frame_center[1] - object_center[1]
                                            distance = int(np.sqrt(dx**2 + dy**2))
                                            draw_text_cn(vis, f"距离: {distance}px", 
                                                       (10, 60), font_size=16, color=FRONTEND_COLORS["muted"])
                                            
                                            if t_now - last_center_guide_time > GUIDANCE_INTERVAL_SEC:
                                                play_guidance_audio(direction)
                                                last_center_guide_time = t_now
                                    else:
                                        try:
                                            bridge_io.send_ui_final("✓ 物品已成功移到中心！")
                                        except Exception:
                                            pass
                                        draw_text_cn(vis, "✓ 物品已成功移到中心！", 
                                                   (10, 60), font_size=18, color=FRONTEND_COLORS["ok"])
                                        
                                        if t_now - last_center_guide_time > 1.0:
                                            print("[CENTER] 进入手部追踪模式")
                                            try:
                                                bridge_io.send_ui_final("进入手部追踪模式")
                                            except Exception:
                                                pass
                                            MODE = "TRACK"
                                else:
                                    draw_text_cn(vis, "正在追踪物体...", (10, 100), font_size=20, color=(255, 255, 0))
                        else:
                            MODE = "SEGMENT"
                            old_gray = None
                            p0 = None
                            print("[CENTER] 光流追踪失败，返回检测模式")
                
                old_gray = gray

            else:
                align_score = 0.0
                range_score = 0.0
                ratio = None

                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                track_frame_count += 1

                relock_done = False
                poly_center = None
                poly_area = 0.0

                camera_movement = np.array([0.0, 0.0])
                
                if background_points is None or track_frame_count % 30 == 0:
                    mask_for_bg = np.ones((H, W), dtype=np.uint8) * 255
                    if last_poly_box:
                        x, y, w, h = last_poly_box
                        expand = 100
                        x1 = max(0, x - expand)
                        y1 = max(0, y - expand)
                        x2 = min(W, x + w + expand)
                        y2 = min(H, y + h + expand)
                        mask_for_bg[y1:y2, x1:x2] = 0
                    
                    try:
                        bg_pts = cv2.goodFeaturesToTrack(gray, maxCorners=20, 
                                                       qualityLevel=0.1, 
                                                       minDistance=30, 
                                                       mask=mask_for_bg)
                        if bg_pts is not None and len(bg_pts) >= 5:
                            background_points = bg_pts
                            old_background_gray = gray.copy()
                    except Exception as e:
                        background_points = None
                
                if old_background_gray is not None and background_points is not None and len(background_points) > 0:
                    try:
                        bg_p1, bg_st, _ = cv2.calcOpticalFlowPyrLK(
                            old_background_gray, gray, background_points, None, **LK_PARAMS
                        )
                        if bg_p1 is not None and bg_st is not None:
                            good_bg_old = background_points[bg_st == 1]
                            good_bg_new = bg_p1[bg_st == 1]
                            if len(good_bg_new) >= 3 and len(good_bg_old) >= 3:
                                bg_movement = np.mean(good_bg_new - good_bg_old, axis=0)
                                camera_movement = bg_movement.reshape(2)
                                background_points = good_bg_new.reshape(-1, 1, 2)
                                old_background_gray = gray.copy()
                    except Exception as e:
                        camera_movement = np.array([0.0, 0.0])

                if old_gray is not None and p0 is not None and len(p0) >= 5:
                    p1, st, err = cv2.calcOpticalFlowPyrLK(old_gray, gray, p0, None, **LK_PARAMS)
                    if p1 is not None and st is not None:
                        good_new = p1[st == 1]
                        if len(good_new) >= 5:
                            p0 = good_new.reshape(-1, 1, 2)
                            hull = cv2.convexHull(good_new.reshape(-1,1,2))
                            poly = hull.reshape(-1, 2)
                            
                            if len(poly) >= 3:
                                latest_det_mask = None
                                if use_yoloe and yoloe_backend is not None:
                                    if track_frame_count % 30 == 0:
                                        print(f"[YOLOE] TRACK模式实时检测第 {track_frame_count} 帧")
                                    
                                    det = yoloe_backend.segment(frame, conf=YOLO_CORRECTION_CONF_THRESHOLD, iou=0.45, imgsz=640, persist=True)
                                    if det["masks"]:
                                        areas = [int(m.sum()) for m in det["masks"]]
                                        j = int(np.argmax(areas))
                                        m = det["masks"][j]
                                        if m.shape[:2] != (H, W):
                                            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
                                        latest_det_mask = (m > 0).astype(np.uint8)
                                        
                                        poly_mask = np.zeros((H, W), dtype=np.uint8)
                                        cv2.fillPoly(poly_mask, [poly.astype(np.int32)], 1)
                                        inter = np.logical_and(latest_det_mask, poly_mask).sum()
                                        union = np.logical_or(latest_det_mask, poly_mask).sum() + 1e-6
                                        iou = inter / union
                                        
                                        if iou > YOLO_CORRECTION_IOU_THRESHOLD:
                                            contours, _ = cv2.findContours(latest_det_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                                            if contours:
                                                largest_contour = max(contours, key=cv2.contourArea)
                                                epsilon = TRACK_EPSILON_FACTOR * cv2.arcLength(largest_contour, True)
                                                poly = cv2.approxPolyDP(largest_contour, epsilon, True).reshape(-1, 2)
                                                
                                                edge_mask = inner_offset_edge(latest_det_mask, offset_px=INNER_OFFSET_PX_LOCK, edge_dilate_px=EDGE_DILATE_PX)
                                                pts = cv2.goodFeaturesToTrack(gray, mask=edge_mask, **FEATURE_PARAMS)
                                                if pts is not None and len(pts) >= 5:
                                                    p0 = pts

                                poly_mask = np.zeros((H, W), dtype=np.uint8)
                                cv2.fillPoly(poly_mask, [poly.astype(np.int32)], 1)
                                last_poly_box = cv2.boundingRect(poly.astype(np.int32))

                                cv2.polylines(vis, [poly.astype(np.int32)], isClosed=True, color=(0, 255, 255), thickness=STROKE_WIDTH)

                                poly_center, poly_area = polygon_center_and_area(poly)

                                if poly_center and hand_center:
                                    object_center = (int(poly_center[0]), int(poly_center[1]))
                                    h_center = (int(hand_center[0]), int(hand_center[1]))
                                    
                                    draw_measure_arrow(vis, h_center, object_center)

                                    dx = object_center[0] - h_center[0]
                                    dy = object_center[1] - h_center[1]
                                    distance = np.sqrt(dx**2 + dy**2)
                                    diag = np.sqrt(W**2 + H**2)
                                    align_score = max(0.0, 1.0 - (distance / (ALIGN_LOOSE_PCT * diag)))

                                    if hand_area > 0 and poly_area > 0:
                                        ratio = poly_area / hand_area
                                        diff_ratio = abs(ratio - RATIO_IDEAL)
                                        range_score = max(0.0, 1.0 - (diff_ratio / RATIO_TOL))

                                        draw_text_cn(vis, f"比例: {ratio:.2f}", (10, 100), font_size=16, color=(255, 255, 0))

                                        if ratio < RATIO_IDEAL - RATIO_TOL:
                                            draw_text_cn(vis, "向前靠近", (10, 120), font_size=16, color=FRONTEND_COLORS["accent"])
                                            if t_now - last_guidance_time > GUIDANCE_INTERVAL_SEC:
                                                play_guidance_audio("向前")
                                                last_guidance_time = t_now
                                        elif ratio > RATIO_IDEAL + RATIO_TOL:
                                            draw_text_cn(vis, "后退", (10, 120), font_size=16, color=FRONTEND_COLORS["accent"])
                                            if t_now - last_guidance_time > GUIDANCE_INTERVAL_SEC:
                                                play_guidance_audio("后退")
                                                last_guidance_time = t_now
                                        else:
                                            draw_text_cn(vis, "保持距离", (10, 120), font_size=16, color=FRONTEND_COLORS["ok"])

                                    if grasp_now:
                                        draw_text_cn(vis, "✓ 已抓取！", (10, 140), font_size=18, color=FRONTEND_COLORS["ok"])
                                        play_guidance_audio("OK")

                                draw_progress_bars(vis, align_score, range_score)

                    else:
                        draw_text_cn(vis, "追踪丢失，重新检测...", (10, 100), font_size=18, color=(0, 0, 255))
                        MODE = "SEGMENT"
                        old_gray = None
                        p0 = None

                old_gray = gray

            if not headless:
                cv2.imshow(WINDOW, vis)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('r'):
                    MODE = "SEGMENT"
                    old_gray = None
                    p0 = None
                    last_detected_mask = None
                    print("[USER] 重置到检测模式")

            push_raw_jpeg(cv2.imencode('.jpg', vis)[1].tobytes())

    except KeyboardInterrupt:
        print("[YOLOMEDIA] Keyboard interrupt")
    except Exception as e:
        print(f"[YOLOMEDIA] Error: {e}", flush=True)
        import traceback
        traceback.print_exc()
    finally:
        if not headless:
            cv2.destroyAllWindows()

if __name__ == "__main__":
    main()