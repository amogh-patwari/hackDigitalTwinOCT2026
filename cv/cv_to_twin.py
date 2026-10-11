import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path

import cv2

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

CLASSES = [
    "person", "chair", "sofa", "bench",
    "ceiling fan", "table fan", "window", "door",
    "light", "air conditioner", "tv", "laptop", "projector",
]
SEAT_TYPES = {"chair", "sofa", "bench"}


def overlap_ratio(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_b = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / area_b


def light_state(frame, box):
    x1, y1, x2, y2 = [int(v) for v in box]
    crop = frame[max(y1, 0):max(y2, 0), max(x1, 0):max(x2, 0)]
    if crop.size == 0:
        return "unknown"
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return "on" if gray.mean() > 170 else "off"


def build_payload(dets, frame, room_id, seats_total_override=None):
    h, w = frame.shape[:2]
    persons = [d for d in dets if d["type"] == "person"]

    objects, seats_total, seats_occupied = [], 0, 0
    for d in dets:
        t, box = d["type"], d["box"]
        state = "unknown"

        if t == "person":
            state = "present"
        elif t in SEAT_TYPES:
            seats_total += 1
            occupied = any(overlap_ratio(p["box"], box) > 0.25 for p in persons)
            seats_occupied += int(occupied)
            state = "occupied" if occupied else "vacant"
        elif t == "light":
            state = light_state(frame, box)

        objects.append({
            "type": t,
            "x": round((box[0] + box[2]) / 2 / w, 3),
            "y": round((box[1] + box[3]) / 2 / h, 3),
            "confidence": round(float(d["conf"]), 2),
            "state": state,
        })

    if seats_total_override is not None:
        seats_total = seats_total_override
    seats_occupied = min(seats_occupied, seats_total)

    return {
        "room_id": room_id,
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "people_count": len(persons),
        "seats_total": seats_total,
        "seats_occupied": seats_occupied,
        "objects": objects,
    }


def detect(model, frame, conf, imgsz, device):
    result = model.predict(frame, conf=conf, imgsz=imgsz, device=device, verbose=False)[0]
    dets = []
    for b in result.boxes:
        name = model.names[int(b.cls[0])]
        dets.append({
            "type": name.replace(" ", "_"),
            "conf": float(b.conf[0]),
            "box": tuple(float(v) for v in b.xyxy[0]),
        })
    return dets


def write_json(payload, out_path, log=False):
    tmp = out_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, out_path)
    if log:
        with open(Path(out_path).with_suffix(".jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(payload) + "\n")


def main():
    import torch
    from ultralytics import YOLOWorld

    p = argparse.ArgumentParser(description="CV module -> digital twin JSON")
    p.add_argument("--source", default="0")
    p.add_argument("--room-id", default="room_01")
    p.add_argument("--out", default="cv_output.json")
    p.add_argument("--model", default="yolov8s-world.pt")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="auto")
    p.add_argument("--seats-total", type=int, default=None)
    p.add_argument("--interval", type=float, default=2.0)
    p.add_argument("--log", action="store_true")
    p.add_argument("--show", action="store_true")
    args = p.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    model = YOLOWorld(args.model)
    model.set_classes(CLASSES)

    if Path(args.source).suffix.lower() in IMAGE_EXTS:
        frame = cv2.imread(args.source)
        if frame is None:
            raise FileNotFoundError(f"Could not read image: {args.source}")
        payload = build_payload(detect(model, frame, args.conf, args.imgsz, device),
                                frame, args.room_id, args.seats_total)
        write_json(payload, args.out, args.log)
        print(json.dumps(payload, indent=2))
        print(f"\nSaved -> {args.out}")
        return

    cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source: {args.source}")

    print(f"Writing {args.out} every {args.interval}s. Press Ctrl+C to stop.")
    last = 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if time.time() - last >= args.interval:
                last = time.time()
                payload = build_payload(detect(model, frame, args.conf, args.imgsz, device),
                                        frame, args.room_id, args.seats_total)
                write_json(payload, args.out, args.log)
                print(f"[{payload['timestamp']}] people={payload['people_count']} "
                      f"seats={payload['seats_occupied']}/{payload['seats_total']}")
            if args.show:
                cv2.imshow("CV preview (q to quit)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()