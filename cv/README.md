# Room CV Module (Digital Twin)

Computer vision module that detects people, seats and room objects (fans, windows, lights, doors, etc.) from a room image, video or webcam using **YOLO-World** (built on PyTorch). It outputs a JSON file that is passed to the Digital Twin module.

## Files

| File | Purpose |
|---|---|
| `cv_to_twin.py` | Main module. Produces the JSON for the digital twin |
| `room_detector.py` | Visual demo. Draws boxes on the image/video |
| `requirements.txt` | Python dependencies |
| `sample_output.json` | Example of the output format |

## Setup

Requires Python 3.9 or newer.

```bash
git clone <your-repo-url>
cd <your-repo-folder>

python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Mac/Linux

pip install -r requirements.txt
```

The YOLO model (`yolov8s-world.pt`) downloads automatically on the first run, so internet is needed once.

## Usage

**Image**
```bash
python cv_to_twin.py --source room.jpg --room-id R101
```

**Webcam** (updates the JSON every 2 seconds, `Ctrl+C` to stop)
```bash
python cv_to_twin.py --source 0 --room-id R101 --interval 2
```

**Video file**
```bash
python cv_to_twin.py --source room.mp4 --room-id R101
```

**Visual demo (boxes drawn on the image)**
```bash
python room_detector.py --source room.jpg --room
```

### Options for `cv_to_twin.py`

| Option | Description | Default |
|---|---|---|
| `--source` | `0` for webcam, or path to an image/video | `0` |
| `--room-id` | Room identifier included in the output | `room_01` |
| `--out` | Output JSON file name | `cv_output.json` |
| `--conf` | Confidence threshold (lower finds more, less accurate) | `0.25` |
| `--fan-light-conf` | Lower threshold used only for fans and lights (small, high up, blurred) | `0.12` |
| `--imgsz` | Inference size. Bigger helps small fans/lights, slower | `960` |
| `--estimate-fan-state` | Experimental: guess fan on/off from blade blur (tune `--fan-blur-threshold`) | off |
| `--seats-total` | Fixed number of seats in the room (overrides what the camera sees) | auto |
| `--interval` | Seconds between updates for webcam/video | `2.0` |
| `--log` | Also append every update to `cv_output.jsonl` (history) | off |
| `--show` | Show a live preview window | off |
| `--device` | `auto`, `cpu` or `cuda:0` | `auto` |

## Output format

Saved to `cv_output.json`:

```json
{
  "room_id": "R101",
  "timestamp": "2026-10-11T16:14:02+05:30",
  "people_count": 1,
  "seats_total": 2,
  "seats_occupied": 1,
  "objects": [
    {"type": "person", "x": 0.234, "y": 0.646, "confidence": 0.91, "state": "present"},
    {"type": "chair", "x": 0.234, "y": 0.76, "confidence": 0.8, "state": "occupied"},
    {"type": "ceiling_fan", "x": 0.508, "y": 0.042, "confidence": 0.55, "state": "unknown"}
  ]
}
```

### Field reference

| Field | Meaning |
|---|---|
| `room_id` | Room identifier passed with `--room-id` |
| `timestamp` | ISO-8601 time of the detection |
| `people_count` | Number of people detected |
| `seats_total` | Number of seats (chair, sofa, bench) seen, or the `--seats-total` value |
| `seats_occupied` | Seats overlapping with a detected person |
| `objects[].type` | Object name, lowercase with underscores (e.g. `ceiling_fan`, `air_conditioner`) |
| `objects[].x`, `objects[].y` | Centre of the object, normalised 0 to 1 (`0,0` = top-left of the image) |
| `objects[].confidence` | Detection confidence, 0 to 1 |
| `objects[].state` | See below |

### Object types detected

`person`, `chair`, `sofa`, `bench`, `ceiling_fan`, `table_fan`, `window`, `door`, `light`, `air_conditioner`, `tv`, `laptop`, `projector`

### State values

| Object | Possible `state` |
|---|---|
| `person` | `present` |
| `chair` / `sofa` / `bench` | `occupied`, `vacant` |
| `light` | `on`, `off` (estimated from brightness) |
| `ceiling_fan` / `table_fan` | `unknown` (or `on`/`off` with `--estimate-fan-state`) |
| everything else | `unknown` |

## Limitations

- If `people_count` is bigger than `seats_total`, chairs are hidden; pass `--seats-total`.
- A single frame cannot show whether a fan is running or a window is open, so those have `state: "unknown"`.
- `x`, `y` are image coordinates, not real room coordinates. The digital twin needs to map them to its own room layout.
- Detection accuracy depends on lighting and camera angle. Lower `--conf` (for example `0.2`) if windows or fans are missed.
- A custom-trained model on images of the target room would be more accurate than the general YOLO-World model.
