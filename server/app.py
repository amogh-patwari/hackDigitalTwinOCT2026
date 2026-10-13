"""Unified Backend: Digital Twin Telemetry + Advanced Energy & Demand Limiter + Live CV Vision + GenAI.
Run from this folder:  uvicorn app:app --reload --port 8000   then open http://localhost:8000
"""
import io
import json
import sys
import base64
import itertools
from pathlib import Path
from typing import Optional, List, Dict, Any
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / "genai" / "env")
load_dotenv(ROOT / "genai" / ".env")
sys.path.insert(0, str(ROOT / "genai"))
sys.path.insert(0, str(ROOT / "server"))

try:
    from genai_service import analyze_room
    from schemas import GenAIInput
except Exception as e:
    analyze_room = None
    print("GenAI unavailable:", e)

from energy_model import AdvancedEnergyEngine, EnergyLimitConfig, ThermalState
from cv_pipeline import cv_engine

CV_FILE = ROOT / "digital twin" / "cv_output.json"

app = FastAPI(title="Green Building Digital Twin & Energy Optimizer")
state, counter = {}, itertools.count(101)
energy_engine = AdvancedEnergyEngine()


class FrameInput(BaseModel):
    image_base64: str
    room_id: str = "ROOM_101"


class Telemetry(BaseModel):
    zone_id: str
    timestamp: str
    occupancy_count: int
    lights_detected: bool
    hvac_active: bool
    current_load_kw: float
    ambient_temp_c: float = 32.0
    setpoint_temp_c: float = 22.0
    room_temp_c: float = 24.5
    tariff: float = 7.80
    emission_factor: float = 0.82
    hvac_level: str = "MED"
    fan_on: bool = False
    demand_limit_kw: float = 4.0


def compute_metrics(t: Telemetry) -> Dict[str, Any]:
    # Update engine limit if sent
    energy_engine.cfg.max_demand_limit_kw = t.demand_limit_kw

    thermal_state = ThermalState(
        zone_id=t.zone_id,
        ambient_temp_c=t.ambient_temp_c,
        room_temp_c=t.room_temp_c,
        setpoint_temp_c=t.setpoint_temp_c,
        occupancy_count=t.occupancy_count,
        lights_active=t.lights_detected,
        fan_active=t.fan_on,
        hvac_state=t.hvac_level if t.hvac_active else "OFF",
    )

    opt = energy_engine.optimize(thermal_state)

    # Base rated capacity for the space
    p_base_kw = 5.2
    active = t.current_load_kw if t.current_load_kw > 0 else opt.current_load_kw
    waste = active if t.occupancy_count == 0 else max(0.0, opt.potential_savings_kw)

    return {
        "zone_id": t.zone_id,
        "timestamp": t.timestamp,
        "occupancy_count": t.occupancy_count,
        "p_base_kw": p_base_kw,
        "p_active_kw": round(active, 2),
        "p_waste_kw": round(waste, 2),
        "burn_rate_inr_hr": opt.burn_rate_inr_hr,
        "optimized_burn_rate_inr_hr": opt.optimized_burn_rate_inr_hr,
        "hourly_savings_inr": opt.hourly_savings_inr,
        "wastage_index_pct": round((waste / active * 100.0), 1) if active > 0 else 0.0,
        "carbon_kg_hr": opt.carbon_emissions_kg_hr,
        "monthly_loss_inr": opt.monthly_projected_savings_inr if t.occupancy_count == 0 else round(waste * 8 * 24 * t.tariff, 2),
        "demand_limit_status": opt.demand_limit_status,
        "demand_utilization_pct": opt.demand_utilization_pct,
        "thermal_comfort_pmv": opt.thermal_comfort_pmv,
        "recommended_setpoint_c": opt.recommended_setpoint_c,
        "recommended_actions": opt.recommended_actions,
        "bacnet_commands": opt.bacnet_commands,
    }


@app.post("/api/cv/process_frame")
def process_camera_frame(req: FrameInput):
    """Real-time browser webcam / video frame processing with YOLO detection overlay."""
    try:
        raw_b64 = req.image_base64
        if "," in raw_b64:
            raw_b64 = raw_b64.split(",", 1)[1]
        img_bytes = base64.b64decode(raw_b64)
        nparr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if frame is None:
            return {"error": "Could not decode frame", "available": False}

        result = cv_engine.process_frame(frame, req.room_id)
        return result
    except Exception as e:
        return {"error": str(e), "available": False}


@app.get("/api/cv/latest")
def cv_latest():
    """Returns the latest detection state (from live stream or disk JSON)."""
    # Priority 1: Live memory result if recently processed
    if cv_engine.last_result and (datetime_diff := (cv_engine.last_result.get("people_count") is not None)):
        return cv_engine.last_result

    # Priority 2: Fallback to cv_output.json
    try:
        d = json.loads(CV_FILE.read_text(encoding="utf-8-sig"))
        lights = [o for o in d.get("objects", []) if o.get("type") in ("light", "ceiling_light", "led_tube_light")]
        on = [o for o in lights if o.get("state") == "on"]
        return {
            "available": True,
            "room_id": d.get("room_id", "ROOM_101"),
            "occupancy_count": d.get("people_count", 0),
            "lights_detected": bool(on),
            "light_confidence": max([o.get("confidence", 0) for o in on], default=0.85) if on else 0.0,
            "seats_total": d.get("seats_total", 0),
            "seats_occupied": d.get("seats_occupied", 0),
        }
    except Exception:
        return {"available": False}


@app.post("/api/twin/telemetry")
def telemetry(t: Telemetry):
    state[t.zone_id] = t
    return compute_metrics(t)


@app.post("/api/twin/audit")
def audit(t: Telemetry):
    m = compute_metrics(t)
    actions = m.get("recommended_actions", [])
    kw = round(sum(abs(i.get("delta_kw", 0)) for i in actions), 2)

    root_cause = ""
    if t.occupancy_count == 0 and actions:
        root_cause = f"Phantom Load Anomaly: Zone {t.zone_id} is completely unoccupied while {m['p_active_kw']} kW active power remains running."
    elif m["demand_limit_status"] == "EXCEEDED":
        root_cause = f"Peak Demand Violation: Active load of {m['p_active_kw']} kW exceeds the target limit of {t.demand_limit_kw} kW by {round(m['p_active_kw'] - t.demand_limit_kw, 2)} kW."
    elif t.setpoint_temp_c < 24.0:
        root_cause = f"Thermal Inefficiency: Thermostat at {t.setpoint_temp_c}°C causes compressor over-cooling. Raising setpoint to {m['recommended_setpoint_c']}°C maintains comfort while cutting load."
    else:
        root_cause = "Nominal operation: Loads and environmental setpoints are optimized within green thresholds."

    # Call Gemini GenAI Service
    if analyze_room and actions:
        try:
            prompt_input = GenAIInput(
                room_id=t.zone_id,
                timestamp=t.timestamp,
                utilisation_pct=min(100.0, (t.occupancy_count / 40.0) * 100.0),
                energy_kwh_est=m["p_active_kw"],
                cost_inr_est=m["burn_rate_inr_hr"],
                co2_kg_est=m["carbon_kg_hr"],
                data_source="estimated",
                alerts=[f"{i['device']}: {i['reason']}" for i in actions],
                user_question="Explain the operational root cause and recommend immediate BACnet actuator dispatch commands."
            )
            g = analyze_room(prompt_input)
            if g.answer and not g.answer.startswith("The AI service is unavailable"):
                root_cause = g.answer
            elif g.summary:
                root_cause = g.summary
        except Exception as e:
            print("GenAI LLM audit call exception:", e)

    return {
        "ticket_id": f"TKT-{''.join(c for c in t.zone_id if c.isdigit()) or '101'}-{next(counter):03d}",
        "status": "OPTIMIZATION_REQUIRED" if actions else "NOMINAL",
        "anomaly": "Zero-Occupancy Phantom Waste" if (t.occupancy_count == 0 and actions) else (
            "Demand Limit Exceeded" if m["demand_limit_status"] == "EXCEEDED" else "Thermal Inefficiency"
        ) if actions else "None",
        "root_cause": root_cause,
        "action_items": actions,
        "bacnet_commands": m.get("bacnet_commands", []),
        "projected_savings_kwh": kw,
        "projected_cost_saved_inr": round(kw * t.tariff, 2),
        "carbon_avoided_kg": round(kw * t.emission_factor, 2),
        "target_setpoint_c": m["recommended_setpoint_c"]
    }


class Apply(BaseModel):
    zone_id: str
    action_items: list[dict]


@app.post("/api/twin/apply")
def apply(a: Apply):
    """Applies the optimization actuation back to the twin."""
    out = {}
    for i in a.action_items:
        dev = i.get("device", "")
        cmd = i.get("command", "")
        if "LIGHT" in dev:
            out["lights"] = False
        if "FAN" in dev:
            out["fan"] = False
        if "HVAC" in dev or "CHILLER" in dev:
            out.update(hvac="ECO", setpoint=24.5)
    return {"zone_id": a.zone_id, "applied": out}


@app.get("/")
def index():
    return FileResponse(ROOT / "web" / "index.html")


app.mount("/static", StaticFiles(directory=ROOT / "web"), name="static")
