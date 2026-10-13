"""
Room object + human detector using YOLO (Ultralytics) running on PyTorch.

Usage examples:
    python room_detector.py --source 0                  # webcam
    python room_detector.py --source room.jpg           # single image
    python room_detector.py --source room.mp4 --save    # video file, save output
"""
import argparse
import time
from collections import Counter
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO, YOLOWorld

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Preset list for --room (includes things the normal COCO model cannot detect)
ROOM_CLASSES = [
    "person", "ceiling fan", "ceiling fan with blades", "table fan", "window", "door", "curtain",
    "chair", "table", "sofa", "bed", "tv", "laptop", "air conditioner",
    "ceiling light", "led tube light", "bookshelf", "plant", "clock", "bottle",
]
PERSON_COLOR = (0, 0, 255)   # red  (BGR)
OBJECT_COLOR = (0, 200, 0)   # green (BGR)


def pick_device(requested: str) -> str:
    """Choose GPU (CUDA / Apple MPS) if available, otherwise CPU."""
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda:0"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def draw_results(frame, result, names):
    """Draw boxes + labels, return annotated frame and a Counter of detected classes."""
    counts = Counter()
    for box in result.boxes:
        cls_id = int(box.cls[0])
        label = names[cls_id]
        conf = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        counts[label] += 1

        color = PERSON_COLOR if label == "person" else OBJECT_COLOR
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        text = f"{label} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(frame, text, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return frame, counts


def draw_summary(frame, counts, fps=None):
    """Overlay people count and other object counts in the top-left corner."""
    lines = [f"People: {counts.get('person', 0)}"]
    others = {k: v for k, v in counts.items() if k != "person"}
    if others:
        lines.append("Objects: " + ", ".join(f"{k} x{v}" for k, v in sorted(others.items())))
    if fps is not None:
        lines.append(f"FPS: {fps:.1f}")

    y = 25
    for line in lines:
        cv2.putText(frame, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        y += 28
    return frame


def run_on_image(model, path, args, device):
    frame = cv2.imread(path)
    if frame is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    result = model.predict(frame, conf=args.conf, imgsz=args.imgsz,
                           device=device, verbose=False)[0]
    frame, counts = draw_results(frame, result, model.names)
    frame = draw_summary(frame, counts)
    print("Detections:", dict(counts))

    if args.save:
        out = Path(path).with_name(Path(path).stem + "_detected.jpg")
        cv2.imwrite(str(out), frame)
        print(f"Saved: {out}")
    cv2.imshow("Room Detector (press any key to close)", frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def run_on_stream(model, source, args, device):
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source: {source}")

    writer = None
    if args.save:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
        writer = cv2.VideoWriter("output.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h))

    prev = time.time()
    print("Running... press 'q' in the video window to quit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        result = model.predict(frame, conf=args.conf, imgsz=args.imgsz,
                               device=device, verbose=False)[0]
        frame, counts = draw_results(frame, result, model.names)

        now = time.time()
        fps = 1.0 / max(now - prev, 1e-6)
        prev = now
        frame = draw_summary(frame, counts, fps)

        if writer:
            writer.write(frame)
        cv2.imshow("Room Detector (press q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    if writer:
        writer.release()
        print("Saved: output.mp4")
    cv2.destroyAllWindows()


def main():
    p = argparse.ArgumentParser(description="YOLO room object & human detector")
    p.add_argument("--source", default="0", help="0 for webcam, or path to image/video")
    p.add_argument("--model", default=None,
                   help="default: yolov8n.pt (standard) or yolov8s-world.pt (custom classes)")
    p.add_argument("--classes", default=None,
                   help='comma-separated things to find, e.g. "person,ceiling fan,window"')
    p.add_argument("--room", action="store_true",
                   help="use the built-in room preset (person, fan, window, door, ...)")
    p.add_argument("--conf", type=float, default=0.4, help="confidence threshold")
    p.add_argument("--imgsz", type=int, default=640, help="inference image size")
    p.add_argument("--device", default="auto", help="auto | cpu | cuda:0 | mps")
    p.add_argument("--save", action="store_true", help="save annotated output")
    args = p.parse_args()

    device = pick_device(args.device)
    print(f"PyTorch {torch.__version__} | device: {device}")

    if args.room or args.classes:
        names = ROOM_CLASSES if args.room else [c.strip() for c in args.classes.split(",") if c.strip()]
        print("Detecting:", ", ".join(names))
        model = YOLOWorld(args.model or "yolov8s-world.pt")  # auto-downloads on first run
        model.set_classes(names)
    else:
        model = YOLO(args.model or "yolov8n.pt")  # auto-downloads on first run

    if Path(args.source).suffix.lower() in IMAGE_EXTS:
        run_on_image(model, args.source, args, device)
    else:
        run_on_stream(model, args.source, args, device)


if __name__ == "__main__":
    main()
