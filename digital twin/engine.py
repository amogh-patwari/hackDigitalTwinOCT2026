"""Processing logic: validate s's CV JSON, then compute the twin output for a.

No Streamlit in here, so it can be tested on its own.
"""
import math
import re
from datetime import datetime, timezone

import config


# ---------- small helpers ----------

def ts_key(ts):
    """Parse an ISO timestamp into a naive UTC datetime (raises if invalid)."""
    s = str(ts).strip()
    if s[-1:] in ("Z", "z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


def _to_int(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float) and math.isfinite(v) and v.is_integer():
        return int(v)
    if isinstance(v, str):
        try:
            return int(v.strip())
        except ValueError:
            return None
    return None


def _to_float(v):
    if isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def categorise(type_name):
    """Map a free-text CV label ('ceiling light', 'Air Conditioner') to a category."""
    norm = " " + re.sub(r"[^a-z0-9]+", " ", str(type_name).lower()).strip() + " "
    for cat, phrases in config.CATEGORY_PHRASES.items():
        for p in phrases:
            if f" {p} " in norm:
                return cat
    return "other"


def parse_state(s):
    if isinstance(s, bool):
        return "on" if s else "off"
    if s is None:
        return "unknown"
    v = str(s).strip().lower()
    if v in config.ON_VALUES:
        return "on"
    if v in config.OFF_VALUES:
        return "off"
    return "unknown"


# ---------- input validation ----------

def validate_reading(r):
    """Check one CV reading from s.

    Returns (errors, warnings, clean). If errors is non-empty the reading must
    not be used and clean is None.
    """
    errors, warnings = [], []
    if not isinstance(r, dict):
        return ["Reading is not a JSON object"], [], None

    room_id = r.get("room_id")
    if room_id is None or str(room_id).strip() == "":
        errors.append("room_id is missing")

    ts = r.get("timestamp")
    try:
        ts_key(ts)
    except Exception:
        errors.append("timestamp is missing or not ISO format (e.g. 2026-10-11T12:30:00)")

    counts = {}
    for name in ("people_count", "seats_total", "seats_occupied"):
        v = _to_int(r.get(name))
        if v is None or v < 0:
            errors.append(f"{name} must be a whole number >= 0")
        counts[name] = v

    raw_objects = r.get("objects")
    objects = []
    if raw_objects is None:
        warnings.append("objects is missing, treated as no detections")
    elif not isinstance(raw_objects, list):
        errors.append("objects must be a list")
    else:
        skipped = 0
        clamped = 0
        for o in raw_objects:
            if not isinstance(o, dict):
                skipped += 1
                continue
            t = o.get("type")
            x, y = _to_float(o.get("x")), _to_float(o.get("y"))
            conf = _to_float(o.get("confidence"))
            if not isinstance(t, str) or not t.strip() or x is None or y is None \
                    or conf is None or not (0.0 <= conf <= 1.0):
                skipped += 1
                continue
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                clamped += 1
                x, y = min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0)
            objects.append({
                "type": t.strip(),
                "category": categorise(t),
                "x": x, "y": y,
                "confidence": conf,
                "state": parse_state(o.get("state")),
            })
        if skipped:
            warnings.append(f"{skipped} object(s) skipped (need type, x, y and confidence 0-1)")
        if clamped:
            warnings.append(f"{clamped} object position(s) were outside 0-1 and were clamped for display")

    measured = None
    if r.get("measured_energy_kwh") is not None:
        measured = _to_float(r.get("measured_energy_kwh"))
        if measured is None or measured < 0:
            warnings.append("measured_energy_kwh ignored (must be a number >= 0)")
            measured = None

    if errors:
        return errors, warnings, None

    clean = {
        "room_id": str(room_id).strip(),
        "timestamp": str(ts).strip(),
        "people_count": counts["people_count"],
        "seats_total": counts["seats_total"],
        "seats_occupied": counts["seats_occupied"],
        "objects": objects,
        "measured_energy_kwh": measured,
    }
    return [], warnings, clean


# ---------- twin computation ----------

def compute_twin(clean, settings, tariff, duration_h, min_conf, assume_unknown_on=False):
    """Turn one validated CV reading into the twin output for a.

    Returns {"output": {...agreed fields...}, "details": {...extra info for the UI...}}
    """
    settings = settings or {}
    room_type = settings.get("room_type", "unspecified")
    area = _to_float(settings.get("area_m2")) or 0.0

    objs = clean["objects"]
    def _thr(o):
        return min(min_conf, config.CATEGORY_MIN_CONF.get(o["category"], min_conf))

    used = [o for o in objs if o["confidence"] >= _thr(o)]
    ignored_low_conf = len(objs) - len(used)

    appliances = [o for o in used if o["category"] in config.APPLIANCE_WATTS]
    on_list = []
    for o in appliances:
        if o["state"] == "on":
            on_list.append({
                "type": o["type"], "category": o["category"],
                "watts": config.APPLIANCE_WATTS[o["category"]],
                "confidence": o["confidence"],
            })
    unknown_list = [o for o in appliances if o["state"] == "unknown"]
    if assume_unknown_on:
        # CV cannot see on/off for fans, AC, laptops from one frame. Count them as on
        # (worst case) so their energy is not silently 0, and say so in the alerts.
        for o in unknown_list:
            on_list.append({
                "type": o["type"], "category": o["category"],
                "watts": config.APPLIANCE_WATTS[o["category"]],
                "confidence": o["confidence"], "assumed": True,
            })

    power_w = sum(a["watts"] for a in on_list)
    if clean["measured_energy_kwh"] is not None:
        energy = clean["measured_energy_kwh"]
        data_source = "measured"
    else:
        energy = power_w / 1000.0 * duration_h
        data_source = "estimated"

    cost = energy * tariff
    co2 = energy * config.CO2_KG_PER_KWH

    people = clean["people_count"]
    occ, total = clean["seats_occupied"], clean["seats_total"]
    util = round(occ / total * 100.0, 1) if total > 0 else None

    waste_kwh = energy if (people == 0 and energy > 0) else 0.0
    waste_cost = waste_kwh * tariff

    # ----- alerts -----
    room = clean["room_id"]
    alerts = []
    if people == 0 and on_list:
        names = ", ".join(sorted({a["category"] for a in on_list}))
        alerts.append(
            f"{room}: {len(on_list)} appliance(s) on ({names}) with nobody in the room, "
            f"about {waste_kwh:.3f} kWh / Rs {waste_cost:.2f} wasted over {duration_h:g} h"
        )
    if (util is not None and people > 0 and util < config.LOW_UTILISATION_PCT
            and room_type not in config.NO_UTILISATION_ALERT_TYPES):
        alerts.append(f"{room}: low utilisation, only {util}% of seats in use")
        if any(a["category"] == "ac" for a in on_list):
            alerts.append(f"{room}: AC is on while only {util}% of seats are in use")
    if total > 0 and occ > total:
        alerts.append(f"{room}: CV check needed, seats occupied ({occ}) is more than seats total ({total})")
    elif total > 0 and people > total:
        alerts.append(f"{room}: more people ({people}) than seats ({total})")
    m2_per_person = None
    if area > 0 and people > 0:
        m2_per_person = area / people
        if m2_per_person < config.CROWDED_M2_PER_PERSON:
            alerts.append(f"{room}: crowded, only {m2_per_person:.2f} m2 per person")
    if unknown_list:
        if assume_unknown_on:
            alerts.append(
                f"{room}: {len(unknown_list)} appliance(s) have unknown on/off state and are ASSUMED on in the estimate"
            )
        else:
            alerts.append(
                f"{room}: {len(unknown_list)} appliance(s) have unknown on/off state and are not counted in energy"
            )

    # ----- consistency checks (shown in UI, not alerts for GenAI) -----
    checks = []
    person_objs = [o for o in used if o["category"] == "person"]
    if person_objs and len(person_objs) != people:
        checks.append(
            f"CV listed {len(person_objs)} person detection(s) above the confidence threshold "
            f"but people_count is {people}"
        )
    if ignored_low_conf:
        checks.append(f"{ignored_low_conf} detection(s) ignored (confidence below threshold)")
    if not appliances:
        checks.append("No appliances detected in this reading, so energy is 0")

    output = {
        "room_id": room,
        "timestamp": clean["timestamp"],
        "utilisation_pct": util,
        "energy_kwh_est": round(energy, 3),
        "cost_inr_est": round(cost, 2),
        "co2_kg_est": round(co2, 3),
        "alerts": alerts,
        "data_source": data_source,
    }
    details = {
        "room_type": room_type,
        "area_m2": area,
        "people_count": people,
        "seats_total": total,
        "seats_occupied": occ,
        "power_w": power_w,
        "duration_h": duration_h,
        "tariff": tariff,
        "appliances_on": on_list,
        "unknown_state": [{"type": o["type"], "category": o["category"]} for o in unknown_list],
        "objects_used": used,
        "ignored_low_conf": ignored_low_conf,
        "waste_kwh": round(waste_kwh, 3),
        "waste_cost_inr": round(waste_cost, 2),
        "m2_per_person": m2_per_person,
        "kwh_per_m2": (energy / area) if area > 0 else None,
        "checks": checks,
    }
    return {"output": output, "details": details}


def history_row(result):
    """One row for history.json: the agreed output fields plus waste numbers."""
    row = dict(result["output"])
    row["people_count"] = result["details"]["people_count"]
    row["waste_kwh_est"] = result["details"]["waste_kwh"]
    row["waste_cost_inr_est"] = result["details"]["waste_cost_inr"]
    return row
