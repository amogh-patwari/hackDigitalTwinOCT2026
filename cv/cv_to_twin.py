import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Text prompt given to YOLO-World -> type name written to the JSON.
# Descriptive prompts find fans and lights much better than the bare words,
# and several prompts can map to the same output type.
PROMPTS = {
    "person": "person",
    "chair": "chair",
    "sofa": "sofa",
    "bench": "bench",
    "ceiling fan": "ceiling_fan",
    "ceiling fan with blades": "ceiling_fan",
    "table fan": "table_fan",
    "pedestal fan": "table_fan",
    "ceiling light": "light",
    "led tube light": "light",
    "light panel": "light",
    "window": "window",
    "door": "door",
    "split air conditioner": "air_conditioner",
    "tv": "tv",
    "laptop": "laptop",
    "projector": "projector",
}
SEAT_TYPES = {"chair", "sofa", "bench"}
# Small, high-up, often blurred objects: they get their own lower threshold.
HARD_TYPES = {"ceiling_fan", "table_fan", "light"}


def overlap_ratio(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_b = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / area_b


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _category_group(t: str) -> str:
    if "fan" in t:
        return "fan"
    if "light" in t:
        return "light"
    if t in SEAT_TYPES:
        return "seat"
    return t


def dedupe(dets, thr=0.45):
    """Keep only the highest-confidence box among overlapping ones of the same category."""
    kept = []
    for d in sorted(dets, key=lambda d: -d["conf"]):
        cat_d = _category_group(d["type"])
        if not any(_category_group(k["type"]) == cat_d and iou(k["box"], d["box"]) > thr for k in kept):
            kept.append(d)
    return kept


def _crop(frame, box, pad=0.0):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    x1, x2 = int(max(x1 - pad * bw, 0)), int(min(x2 + pad * bw, w))
    y1, y2 = int(max(y1 - pad * bh, 0)), int(min(y2 + pad * bh, h))
    return frame[y1:y2, x1:x2]


def light_state(frame, box):
    """on/off from brightness. A lit light is bright in absolute terms AND brighter
    than the area around it (so a bright, sunny room does not make every light 'on')."""
    crop = _crop(frame, box)
    if crop.size == 0:
        return "unknown"
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    mean, p90 = float(gray.mean()), float(np.percentile(gray, 90))

    wide = _crop(frame, box, pad=0.75)
    wide_gray = cv2.cvtColor(wide, cv2.COLOR_BGR2GRAY)
    ring_mean = (wide_gray.sum() - gray.sum()) / max(wide_gray.size - gray.size, 1)

    if p90 >= 235 and mean - ring_mean >= 15:
        return "on"
    if mean >= 190:
        return "on"
    if mean - ring_mean >= 35 and p90 >= 200:
        return "on"
    return "off"


def fan_state(frame, box, blur_threshold):
    """EXPERIMENTAL. A spinning fan smears its blades, a stopped one has sharp edges.
    One frame cannot be sure, so this is only used when --estimate-fan-state is set."""
    crop = _crop(frame, box)
    if crop.size == 0:
        return "unknown"
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
    return "on" if sharpness < blur_threshold else "off"


def build_payload(dets, frame, room_id, seats_total_override=None,
                  estimate_fan=False, fan_blur=60.0):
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
        elif t in ("ceiling_fan", "table_fan") and estimate_fan:
            state = fan_state(frame, box, fan_blur)

        objects.append({
            "type": t,
            "x": round((box[0] + box[2]) / 2 / w, 3),
            "y": round((box[1] + box[3]) / 2 / h, 3),
            "confidence": round(float(d["conf"]), 2),
            "state": state,
        })

    if seats_total_override is not None:
        seats_total = seats_total_override
    elif len(persons) > seats_total:
        print(f"WARNING: {len(persons)} people but only {seats_total} seats visible "
              f"(chairs hidden behind desks/people). Pass --seats-total for a correct "
              f"utilisation figure.")
    seats_occupied = min(seats_occupied, seats_total)

    return {
        "room_id": room_id,
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "people_count": len(persons),
        "seats_total": seats_total,
        "seats_occupied": seats_occupied,
        "objects": objects,
    }


def detect(model, frame, conf, hard_conf, imgsz, device):
    # Run at the lowest threshold, then apply per-type thresholds below.
    result = model.predict(frame, conf=min(conf, hard_conf), imgsz=imgsz,
                           device=device, verbose=False)[0]
    dets = []
    for b in result.boxes:
        prompt = model.names[int(b.cls[0])]
        t = PROMPTS.get(prompt, prompt.replace(" ", "_"))
        c = float(b.conf[0])
        if c < (hard_conf if t in HARD_TYPES else conf):
            continue
        dets.append({"type": t, "conf": c,
                     "box": tuple(float(v) for v in b.xyxy[0])})
    return dedupe(dets)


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
    p.add_argument("--fan-light-conf", type=float, default=0.12,
                   help="lower threshold used only for fans and lights")
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--device", default="auto")
    p.add_argument("--seats-total", type=int, default=None)
    p.add_argument("--estimate-fan-state", action="store_true",
                   help="experimental: guess fan on/off from blade blur")
    p.add_argument("--fan-blur-threshold", type=float, default=60.0)
    p.add_argument("--interval", type=float, default=2.0)
    p.add_argument("--log", action="store_true")
    p.add_argument("--show", action="store_true")
    args = p.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    model = YOLOWorld(args.model)
    model.set_classes(list(PROMPTS))

    def run(frame):
        dets = detect(model, frame, args.conf, args.fan_light_conf, args.imgsz, device)
        return build_payload(dets, frame, args.room_id, args.seats_total,
                             args.estimate_fan_state, args.fan_blur_threshold)

    if Path(args.source).suffix.lower() in IMAGE_EXTS:
        frame = cv2.imread(args.source)
        if frame is None:
            raise FileNotFoundError(f"Could not read image: {args.source}")
        payload = run(frame)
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
                payload = run(frame)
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
