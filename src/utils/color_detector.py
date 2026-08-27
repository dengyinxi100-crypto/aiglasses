import cv2
import numpy as np

class ColorDetector:
    def __init__(self):
        self.color_ranges = {
            "Red": [(0, 80, 50), (10, 255, 255), (170, 80, 50), (180, 255, 255)],
            "Orange": [(11, 80, 50), (25, 255, 255)],
            "Yellow": [(26, 80, 50), (34, 255, 255)],
            "Green": [(35, 80, 50), (77, 255, 255)],
            "Blue": [(100, 80, 50), (124, 255, 255)],
            "Purple": [(125, 80, 50), (150, 255, 255)],
            "Black": [(0, 0, 0), (180, 255, 60)],
            "White": [(0, 0, 180), (180, 50, 255)]
        }

    def get_dominant_color(self, roi):
        if roi is None or roi.size == 0:
            return "Unknown"
        roi_blur = cv2.GaussianBlur(roi, (5, 5), 0)
        hsv_roi = cv2.cvtColor(roi_blur, cv2.COLOR_BGR2HSV)
        hsv_roi = cv2.resize(hsv_roi, (50, 50))
        height, width = hsv_roi.shape[:2]
        total_pixels = height * width
        if total_pixels == 0:
            return "Unknown"

        max_count = 0
        dominant_color = "Unknown"
        for color, ranges in self.color_ranges.items():
            mask = None
            if color == "Red":
                lower1, upper1, lower2, upper2 = ranges
                mask1 = cv2.inRange(hsv_roi, np.array(lower1), np.array(upper1))
                mask2 = cv2.inRange(hsv_roi, np.array(lower2), np.array(upper2))
                mask = cv2.bitwise_or(mask1, mask2)
            else:
                lower, upper = ranges
                mask = cv2.inRange(hsv_roi, np.array(lower), np.array(upper))
            color_pixels = cv2.countNonZero(mask)
            if color_pixels / total_pixels > 0.2 and color_pixels > max_count:
                max_count = color_pixels
                dominant_color = color

        if dominant_color == "Unknown":
            avg_brightness = np.mean(hsv_roi[:, :, 2])
            dominant_color = "Light" if avg_brightness > 200 else "Dark" if avg_brightness < 50 else "Unknown"
        return dominant_color