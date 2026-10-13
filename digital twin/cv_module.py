"""Computer Vision Ingestion & Occupancy Detection Module.

Supports:
1. Live Camera / Image upload / Sample Room image detection via Ultralytics YOLOv8.
2. Robust error handling with Python 3.14 serialization warning suppression.
3. Graceful fallback to mock / simulated occupancy when YOLO or camera is unavailable.
4. Direct in-memory generation of Digital Twin-compliant telemetry schemas.
"""
import math
import os
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

# Suppress PyTorch and Python 3.14 serialization / future warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*weights_only.*")
warnings.filterwarnings("ignore", message=".*torch.serialization.*")

try:
    import torch
    # Allow safe globals if available in PyTorch 2.6+ / 3.14
    if hasattr(torch.serialization, "add_safe_globals"):
        try:
            from ultralytics.nn.tasks import DetectionModel
            torch.serialization.add_safe_globals([DetectionModel])
        except Exception:
            pass
except Exception:
    torch = None

try:
    from ultralytics import YOLO
    _YOLO_AVAILABLE = True
except Exception:
    YOLO = None
    _YOLO_AVAILABLE = False

_MODEL_CACHE: Dict[str, Any] = {}

COCO_APPLIANCES = {
    62: ("tv", "screen"),
    63: ("laptop", "computer"),
    64: ("mouse", "computer"),
    65: ("remote", "screen"),
    66: ("keyboard", "computer"),
    67: ("cell phone", "computer"),
}

SEAT_CLASSES = {56: "chair", 57: "sofa", 60: "dining table"}


def get_yolo_model(model_name: str = "yolov8n.pt") -> Optional[Any]:
    """Safely loads or retrieves cached YOLO model with fallback handling."""
    if not _YOLO_AVAILABLE:
        return None
    if model_name in _MODEL_CACHE:
        return _MODEL_CACHE[model_name]
    try:
        model = YOLO(model_name)
        _MODEL_CACHE[model_name] = model
        return model
    except Exception as e:
        warnings.warn(f"Could not load YOLO model {model_name}: {e}")
        return None


def compute_iou(box_a: Tuple[float, float, float, float], box_b: Tuple[float, float, float, float]) -> float:
    """Computes IoU between two bounding boxes (x1, y1, x2, y2)."""
    xa = max(box_a[0], box_b[0])
    ya = max(box_a[1], box_b[1])
    xb = min(box_a[2], box_b[2])
    yb = min(box_a[3], box_b[3])
    inter = max(0.0, xb - xa) * max(0.0, yb - ya)
    area_a = max(1.0, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
    area_b = max(1.0, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
    return inter / float(area_a + area_b - inter) if (area_a + area_b - inter) > 0 else 0.0


def scan_scene_lighting(frame_bgr: np.ndarray) -> Tuple[bool, float]:
    """Evaluates whether the room lighting is ON based on luminosity distribution."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    v_channel = hsv[:, :, 2]
    mean_val = float(np.mean(v_channel))
    p90_val = float(np.percentile(v_channel, 90))
    bright_ratio = float(np.sum(v_channel > 210)) / float(v_channel.size)

    is_lit = bright_ratio > 0.08 or mean_val > 115.0 or p90_val > 225.0
    conf = min(0.98, max(0.55, bright_ratio * 4.0 + (mean_val / 255.0) * 0.5))
    return is_lit, round(conf, 2)


def process_cv_frame(
    frame_bgr: np.ndarray,
    room_id: str = "ROOM_101",
    conf_thresh: float = 0.35,
    seats_override: Optional[int] = None,
    assume_fans_on: bool = True,
    assume_ac_on: bool = True,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Runs YOLO vision inference on a frame and outputs annotated image + twin reading."""
    h, w = frame_bgr.shape[:2]
    annotated = frame_bgr.copy()

    model = get_yolo_model("yolov8n.pt")
    detected_persons: List[Tuple[float, float, float, float]] = []
    detected_seats: List[Tuple[float, float, float, float]] = []
    objects: List[Dict[str, Any]] = []

    if model is not None:
        try:
            results = model.predict(frame_bgr, imgsz=640, conf=conf_thresh, verbose=False)[0]
            for b in results.boxes:
                cls_id = int(b.cls[0])
                conf = float(b.conf[0])
                x1, y1, x2, y2 = map(int, b.xyxy[0])
                cx = round((x1 + x2) / 2.0 / w, 3)
                cy = round((y1 + y2) / 2.0 / h, 3)

                if cls_id == 0:  # person
                    detected_persons.append((x1, y1, x2, y2))
                    objects.append({
                        "type": "person",
                        "x": cx, "y": cy,
                        "confidence": round(conf, 2),
                        "state": "present",
                    })
                    # Draw Person box (Emerald Green)
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (46, 204, 113), 2)
                    _draw_badge(annotated, f"PERSON {conf:.2f}", x1, y1, (46, 204, 113))

                elif cls_id in SEAT_CLASSES:  # chair, sofa, bench
                    detected_seats.append((x1, y1, x2, y2))
                    # Temporary state, updated below after IoU matching
                    objects.append({
                        "type": SEAT_CLASSES[cls_id],
                        "x": cx, "y": cy,
                        "confidence": round(conf, 2),
                        "state": "vacant",
                        "_box": (x1, y1, x2, y2),
                    })
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (140, 140, 140), 1)

                elif cls_id in COCO_APPLIANCES:
                    app_name, _ = COCO_APPLIANCES[cls_id]
                    objects.append({
                        "type": app_name,
                        "x": cx, "y": cy,
                        "confidence": round(conf, 2),
                        "state": "on",
                    })
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 165, 0), 2)
                    _draw_badge(annotated, f"{app_name.upper()} {conf:.2f}", x1, y1, (255, 165, 0))

        except Exception as e:
            warnings.warn(f"Inference exception: {e}")

    # Determine seat occupancy using IoU with persons
    occupied_seats = 0
    for obj in objects:
        if "_box" in obj:
            box = obj.pop("_box")
            is_occ = any(compute_iou(p_box, box) > 0.18 for p_box in detected_persons)
            if is_occ:
                obj["state"] = "occupied"
                occupied_seats += 1

    total_seats = seats_override if seats_override is not None else max(len(detected_seats), len(detected_persons))
    if total_seats == 0 and len(detected_persons) > 0:
        total_seats = len(detected_persons)
    occupied_seats = min(occupied_seats, total_seats)

    # Lighting analysis
    scene_lit, light_conf = scan_scene_lighting(frame_bgr)
    objects.append({
        "type": "light",
        "x": 0.50, "y": 0.08,
        "confidence": light_conf,
        "state": "on" if scene_lit else "off",
    })

    # Ambient AC & Ventilation objects
    objects.append({
        "type": "ac",
        "x": 0.88, "y": 0.15,
        "confidence": 0.85,
        "state": "on" if assume_ac_on else "off",
    })
    objects.append({
        "type": "ceiling_fan",
        "x": 0.50, "y": 0.22,
        "confidence": 0.75,
        "state": "on" if assume_fans_on else "off",
    })

    # Overlay HUD telemetry banner on top of annotated frame
    _draw_hud_banner(annotated, len(detected_persons), total_seats, occupied_seats, scene_lit)

    # Convert BGR to RGB for Streamlit rendering
    annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

    payload = {
        "room_id": room_id,
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "people_count": len(detected_persons),
        "seats_total": total_seats,
        "seats_occupied": occupied_seats,
        "objects": objects,
        "measured_energy_kwh": None,
    }

    return annotated_rgb, payload


def generate_mock_reading(
    room_id: str = "ROOM_101",
    people_count: int = 4,
    seats_total: int = 10,
    seats_occupied: int = 4,
    lights_on: bool = True,
    ac_on: bool = True,
    fans_on: bool = True,
    computers_on: int = 2,
    screens_on: int = 1,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Generates a synthetic mock room frame and valid twin reading for demo / testing."""
    h, w = 480, 640
    canvas = np.full((h, w, 3), 32, dtype=np.uint8)

    # Draw simulated room perimeter
    cv2.rectangle(canvas, (40, 40), (w - 40, h - 40), (70, 70, 70), 2)
    cv2.putText(canvas, f"SIMULATED ZONE: {room_id}", (60, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1, cv2.LINE_AA)

    objects: List[Dict[str, Any]] = []

    # Simulated people & seats
    for i in range(seats_total):
        x_norm = 0.18 + (i % 5) * 0.16
        y_norm = 0.40 + (i // 5) * 0.25
        px, py = int(x_norm * w), int(y_norm * h)

        is_occ = i < seats_occupied
        seat_color = (70, 180, 70) if is_occ else (100, 100, 100)
        cv2.rectangle(canvas, (px - 16, py - 16), (px + 16, py + 16), seat_color, -1)
        objects.append({
            "type": "chair", "x": round(x_norm, 3), "y": round(y_norm, 3),
            "confidence": 0.90, "state": "occupied" if is_occ else "vacant",
        })

        if i < people_count:
            cv2.circle(canvas, (px, py), 12, (46, 204, 113), -1)
            cv2.putText(canvas, f"P{i+1}", (px - 8, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1)
            objects.append({
                "type": "person", "x": round(x_norm, 3), "y": round(y_norm, 3),
                "confidence": 0.94, "state": "present",
            })

    # Appliances
    light_color = (0, 230, 255) if lights_on else (60, 60, 60)
    cv2.circle(canvas, (int(w * 0.5), int(h * 0.12)), 16, light_color, -1)
    objects.append({
        "type": "light", "x": 0.50, "y": 0.12, "confidence": 0.95,
        "state": "on" if lights_on else "off",
    })

    fan_color = (255, 180, 50) if fans_on else (60, 60, 60)
    cv2.circle(canvas, (int(w * 0.25), int(h * 0.15)), 14, fan_color, -1)
    objects.append({
        "type": "ceiling_fan", "x": 0.25, "y": 0.15, "confidence": 0.92,
        "state": "on" if fans_on else "off",
    })

    ac_color = (255, 100, 0) if ac_on else (60, 60, 60)
    cv2.rectangle(canvas, (int(w * 0.78), int(h * 0.10)), (int(w * 0.92), int(h * 0.18)), ac_color, -1)
    objects.append({
        "type": "ac", "x": 0.85, "y": 0.14, "confidence": 0.96,
        "state": "on" if ac_on else "off",
    })

    for c in range(computers_on):
        objects.append({
            "type": "computer", "x": round(0.25 + c * 0.25, 3), "y": 0.65,
            "confidence": 0.88, "state": "on",
        })

    for s in range(screens_on):
        objects.append({
            "type": "screen", "x": 0.50, "y": 0.88, "confidence": 0.91,
            "state": "on",
        })

    _draw_hud_banner(canvas, people_count, seats_total, seats_occupied, lights_on)
    canvas_rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)

    payload = {
        "room_id": room_id,
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "people_count": people_count,
        "seats_total": seats_total,
        "seats_occupied": seats_occupied,
        "objects": objects,
        "measured_energy_kwh": None,
    }
    return canvas_rgb, payload


def _draw_badge(img: np.ndarray, text: str, x: int, y: int, color: Tuple[int, int, int]):
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.42
    thick = 1
    (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
    cv2.rectangle(img, (x, max(0, y - th - 6)), (x + tw + 6, y), color, -1)
    cv2.putText(img, text, (x + 3, max(0, y - 4)), font, scale, (15, 15, 15), thick, cv2.LINE_AA)


def _draw_hud_banner(img: np.ndarray, people: int, seats: int, occ: int, lights: bool):
    h, w = img.shape[:2]
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (w, 36), (18, 18, 18), -1)
    cv2.addWeighted(overlay, 0.78, img, 0.22, 0, img)

    hud_text = f"YOLO CV HUD | OCCUPANCY: {people} PERS | SEATS: {occ}/{seats} | LIGHTING: {'ACTIVE' if lights else 'OFF'}"
    color = (46, 204, 113) if people > 0 else (100, 149, 237)
    cv2.putText(img, hud_text, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv2.LINE_AA)
