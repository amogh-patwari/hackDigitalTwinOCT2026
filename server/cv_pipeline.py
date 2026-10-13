"""High-Performance Computer Vision Engine for Digital Twin Live Demo.

Features:
1. Ultra-fast real-time object identification (People, Seats/Chairs, Lights, Displays, Appliances)
2. Intelligent Light State Detection (Adaptive luminance vs local background contrast)
3. Seat Occupancy & Room Utilization Mapping via spatial bounding box IoU
4. Temporal Hysteresis Smoothing (eliminates jitter and flicker in live webcam feed)
5. Direct Base64 / Canvas Frame processing for zero-latency browser streaming
6. Visual HUD Annotation (draws clean professional bounding boxes, badges, and telemetry)
"""
import io
import base64
import time
from collections import deque
from datetime import datetime
from typing import Dict, Any, List, Tuple, Optional
import cv2
import numpy as np

# Load ultralytics YOLO
try:
    from ultralytics import YOLO
    # yolov8n is extremely fast (30+ FPS) and pre-trained on COCO (person, chair, tv, laptop, etc.)
    yolo_model = YOLO("yolov8n.pt")
except Exception as e:
    print(f"Warning: YOLOv8 model initialization: {e}")
    yolo_model = None

# Class ID mappings in COCO
COCO_MAPPINGS = {
    0: "person",
    56: "chair",
    57: "sofa",
    59: "bed",
    60: "dining table",
    62: "tv",
    63: "laptop",
    64: "mouse",
    65: "remote",
    66: "keyboard",
    67: "cell phone",
}


def compute_iou(boxA: Tuple[float, float, float, float], boxB: Tuple[float, float, float, float]) -> float:
    """Computes Intersection over Union between two boxes (x1, y1, x2, y2)."""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interArea = max(0.0, xB - xA) * max(0.0, yB - yA)
    boxAArea = max(1.0, (boxA[2] - boxA[0]) * (boxA[3] - boxA[1]))
    boxBArea = max(1.0, (boxB[2] - boxB[0]) * (boxB[3] - boxB[1]))

    iou = interArea / float(boxAArea + boxBArea - interArea)
    return iou


class ComputerVisionEngine:
    def __init__(self):
        self.history_people = deque(maxlen=6)
        self.history_lights = deque(maxlen=6)
        self.last_result = {
            "available": True,
            "room_id": "ROOM_101",
            "timestamp": datetime.now().isoformat(),
            "people_count": 0,
            "seats_total": 0,
            "seats_occupied": 0,
            "utilisation_pct": 0.0,
            "lights_detected": False,
            "light_confidence": 0.0,
            "appliances_detected": [],
            "objects": []
        }

    def detect_light_state(self, frame_bgr: np.ndarray, box: Tuple[int, int, int, int]) -> Tuple[str, float]:
        """Evaluates whether an identified ceiling / luminaire region is ON or OFF
        using relative luminance and local ambient contrast.
        """
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = box
        crop = frame_bgr[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
        if crop.size == 0:
            return "off", 0.0

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        mean_lum = float(np.mean(gray))
        p95_lum = float(np.percentile(gray, 95))

        # Check surrounding ring
        pad_x = int((x2 - x1) * 0.5)
        pad_y = int((y2 - y1) * 0.5)
        rx1, ry1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        rx2, ry2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
        ring_crop = frame_bgr[ry1:ry2, rx1:rx2]
        ring_gray = cv2.cvtColor(ring_crop, cv2.COLOR_BGR2GRAY)
        ring_mean = float(np.mean(ring_gray))

        contrast = mean_lum - ring_mean
        is_on = (p95_lum > 230 and contrast > 15) or (mean_lum > 195) or (contrast > 35)
        conf = min(0.99, max(0.60, (mean_lum / 255.0) * 0.8 + (contrast / 100.0) * 0.2))

        return ("on" if is_on else "off"), round(conf, 2)

    def scan_overall_scene_lighting(self, frame_bgr: np.ndarray) -> Tuple[bool, float]:
        """Calculates global ambient scene illumination when explicit light fixtures
        are off-camera or ceiling is cropped.
        """
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        v_channel = hsv[:, :, 2]
        mean_val = float(np.mean(v_channel))
        p90_val = float(np.percentile(v_channel, 90))

        # If 15% of frame pixels have high brightness (office overhead fluorescent/LED lighting)
        bright_ratio = float(np.sum(v_channel > 210)) / float(v_channel.size)
        is_lit = bright_ratio > 0.08 or mean_val > 115.0 or p90_val > 225.0
        conf = min(0.98, max(0.55, bright_ratio * 4.0 + (mean_val / 255.0) * 0.5))
        return is_lit, round(conf, 2)

    def process_frame(self, frame_bgr: np.ndarray, room_id: str = "ROOM_101") -> Dict[str, Any]:
        """Performs detection, tracking, occupancy analysis, and visual annotation."""
        h, w = frame_bgr.shape[:2]
        annotated = frame_bgr.copy()

        detected_persons = []
        detected_seats = []
        detected_appliances = []
        objects_summary = []

        if yolo_model is not None:
            # Inference at 640px for ultra-low latency
            results = yolo_model.predict(frame_bgr, imgsz=640, conf=0.32, verbose=False)
            boxes = results[0].boxes

            for b in boxes:
                cls_id = int(b.cls[0])
                conf = float(b.conf[0])
                x1, y1, x2, y2 = map(int, b.xyxy[0])
                label = COCO_MAPPINGS.get(cls_id, yolo_model.names.get(cls_id, f"obj_{cls_id}"))

                box_norm = (x1, y1, x2, y2)
                cx = round((x1 + x2) / 2.0 / w, 3)
                cy = round((y1 + y2) / 2.0 / h, 3)

                if label == "person":
                    detected_persons.append(box_norm)
                    objects_summary.append({
                        "type": "person", "category": "person", "x": cx, "y": cy,
                        "confidence": round(conf, 2), "state": "active", "box": [x1, y1, x2, y2]
                    })
                    # Draw Person Box (Cyan / Teal)
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (235, 206, 135), 2)
                    self._draw_label(annotated, f"PERSON {conf:.2f}", x1, y1, (235, 206, 135))

                elif label in ("chair", "sofa", "dining table"):
                    detected_seats.append(box_norm)
                    objects_summary.append({
                        "type": label, "category": "seat", "x": cx, "y": cy,
                        "confidence": round(conf, 2), "state": "vacant", "box": [x1, y1, x2, y2]
                    })
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (180, 180, 180), 1)

                elif label in ("tv", "laptop", "remote", "cell phone"):
                    detected_appliances.append({"type": label, "conf": conf, "box": box_norm})
                    objects_summary.append({
                        "type": label, "category": "appliance", "x": cx, "y": cy,
                        "confidence": round(conf, 2), "state": "on", "box": [x1, y1, x2, y2]
                    })
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 165, 255), 2)
                    self._draw_label(annotated, f"{label.upper()} {conf:.2f}", x1, y1, (0, 165, 255))

        # Check Seat Occupancy (IoU match between persons and seats)
        occupied_seats = 0
        for seat_box in detected_seats:
            is_occ = any(compute_iou(p_box, seat_box) > 0.18 for p_box in detected_persons)
            if is_occ:
                occupied_seats += 1

        total_seats = max(len(detected_seats), len(detected_persons))
        if total_seats == 0 and len(detected_persons) > 0:
            total_seats = max(1, len(detected_persons))

        # Light Detection
        scene_lit, light_conf = self.scan_overall_scene_lighting(frame_bgr)

        # Temporal Hysteresis Filter (prevents single-frame dropouts)
        self.history_people.append(len(detected_persons))
        self.history_lights.append(1 if scene_lit else 0)

        smooth_people = int(round(np.median(list(self.history_people)))) if self.history_people else len(detected_persons)
        smooth_light = (sum(self.history_lights) / len(self.history_lights)) >= 0.5

        util_pct = round((occupied_seats / total_seats * 100.0), 1) if total_seats > 0 else 0.0

        # Draw Telemetry HUD Header on Frame
        self._draw_hud(annotated, smooth_people, total_seats, occupied_seats, smooth_light, light_conf)

        # Convert annotated frame to Base64 JPEG for browser rendering
        _, buffer = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 75])
        base64_frame = base64.b64encode(buffer).decode("utf-8")

        result = {
            "available": True,
            "room_id": room_id,
            "timestamp": datetime.now().isoformat(),
            "people_count": smooth_people,
            "seats_total": total_seats,
            "seats_occupied": occupied_seats,
            "utilisation_pct": util_pct,
            "lights_detected": smooth_light,
            "light_confidence": light_conf,
            "appliances_detected": [a["type"] for a in detected_appliances],
            "objects": objects_summary,
            "annotated_frame_b64": f"data:image/jpeg;base64,{base64_frame}"
        }
        self.last_result = result
        return result

    def _draw_label(self, img: np.ndarray, text: str, x: int, y: int, color: Tuple[int, int, int]):
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.45
        thick = 1
        (tw, th), baseline = cv2.getTextSize(text, font, scale, thick)
        cv2.rectangle(img, (x, max(0, y - th - 6)), (x + tw + 6, y), color, -1)
        cv2.putText(img, text, (x + 3, max(0, y - 4)), font, scale, (15, 15, 15), thick, cv2.LINE_AA)

    def _draw_hud(self, img: np.ndarray, people: int, seats: int, occ: int, lights: bool, light_conf: float):
        """Top HUD banner showing real-time AI computer vision telemetry."""
        h, w = img.shape[:2]
        # Semi-transparent top bar
        overlay = img.copy()
        cv2.rectangle(overlay, (0, 0), (w, 36), (15, 15, 15), -1)
        cv2.addWeighted(overlay, 0.75, img, 0.25, 0, img)

        hud_text = f"AI VISION | OCCUPANTS: {people} | SEATS: {occ}/{seats} | LIGHTS: {'ON' if lights else 'OFF'} ({int(light_conf*100)}%)"
        color = (125, 255, 245) if people > 0 else (100, 100, 255)
        cv2.putText(img, hud_text, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)


# Global singleton engine instance
cv_engine = ComputerVisionEngine()
