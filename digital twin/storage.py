"""Reading s's files and writing the twin outputs for a. No Streamlit in here."""
import json
import os
import re
import tempfile
from pathlib import Path

import config
import engine


def ensure_dirs():
    for d in (config.INPUT_DIR, config.OUTPUT_DIR, config.DATA_DIR):
        d.mkdir(parents=True, exist_ok=True)


def _read_json(path, default):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def _write_json(path, obj):
    """Write atomically so a (GenAI) never reads a half-written file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, ensure_ascii=False)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def safe_name(room_id):
    return re.sub(r"[^A-Za-z0-9_-]+", "_", str(room_id)).strip("_") or "room"


# ---------- reading s's files ----------

def parse_json_bytes(data, name="file"):
    """Parse a CV JSON file. Accepts one reading (object) or a list of readings.

    Returns (list_of_readings, error_message_or_None).
    """
    try:
        obj = json.loads(data.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        return [], f"{name}: not valid JSON ({e})"
    if isinstance(obj, dict):
        return [obj], None
    if isinstance(obj, list):
        return obj, None
    return [], f"{name}: JSON must be an object or a list of objects"


def read_input_folder():
    """Yield (file_name, readings, error) for every .json file in input/, oldest first."""
    files = sorted(config.INPUT_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime)
    for p in files:
        try:
            data = p.read_bytes()
        except OSError as e:
            yield p.name, [], f"{p.name}: cannot read ({e})"
            continue
        readings, err = parse_json_bytes(data, p.name)
        yield p.name, readings, err


# ---------- room settings (room_type, area_m2) ----------

def load_settings():
    data = _read_json(config.SETTINGS_FILE, {})
    return data if isinstance(data, dict) else {}


def save_room_settings(room_id, room_type, area_m2):
    settings = load_settings()
    settings[str(room_id)] = {"room_type": room_type, "area_m2": float(area_m2)}
    _write_json(config.SETTINGS_FILE, settings)


# ---------- outputs for a (GenAI) ----------

def save_outputs(outputs):
    """Write one file per room (latest reading) plus twin_all.json with all rooms."""
    for o in outputs:
        _write_json(config.OUTPUT_DIR / f"twin_{safe_name(o['room_id'])}.json", o)
    _write_json(config.OUTPUT_DIR / "twin_all.json", outputs)


def load_history():
    data = _read_json(config.HISTORY_FILE, [])
    return data if isinstance(data, list) else []


def upsert_history(rows):
    """Add rows to history.json. Same room_id + timestamp replaces the old row,
    so re-processing a file never double counts."""
    existing = {(r.get("room_id"), r.get("timestamp")): r for r in load_history()}
    for r in rows:
        existing[(r["room_id"], r["timestamp"])] = r

    def key(r):
        try:
            return engine.ts_key(r["timestamp"])
        except Exception:
            return engine.ts_key("1970-01-01T00:00:00")

    merged = sorted(existing.values(), key=key)
    _write_json(config.HISTORY_FILE, merged)
    return merged


def clear_history():
    _write_json(config.HISTORY_FILE, [])
