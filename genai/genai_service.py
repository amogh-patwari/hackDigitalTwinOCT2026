import json
import logging
from typing import Optional

try:
    from json_repair import repair_json
except ImportError:
    def repair_json(s: str) -> str:
        return s

try:
    from .llm import ask_llm
    from .schemas import GenAIInput, GenAIOutput, Recommendation
except (ImportError, ValueError):
    from llm import ask_llm
    from schemas import GenAIInput, GenAIOutput, Recommendation

log = logging.getLogger("genai")

SYSTEM_PROMPT = """You are a building sustainability analyst for a college campus
digital twin. You receive JSON describing ONE room: utilisation, estimated
energy (kWh), cost (INR), CO2 (kg), alerts, and whether the data is
"measured" or "estimated".

Rules:
- Use ONLY the numbers and alerts given. Never invent data.
- Do NOT calculate savings in kWh or INR. For each recommendation give only
  "saving_percent": the % of this room's energy_kwh_est that action could
  realistically save (0-100). Be conservative and realistic.
- Give 2 to 4 specific, practical recommendations (lighting, AC/HVAC,
  equipment, scheduling, occupancy-based controls). Tie them to the data
  (low utilisation, alerts, etc.).
- If data_source is "estimated", say in the summary that figures are estimates.
- If user_question is present, answer it in "answer" using only the data.
  If the data cannot answer it, say so. If there is no user_question,
  set "answer" to an empty string.
- "summary": 2 to 3 plain sentences for a facility manager.

Respond with ONLY valid JSON, no markdown, no extra text, in this shape:
{"recommendations": [{"action": "...", "saving_percent": 0}],
 "answer": "...", "summary": "..."}"""


def _extract_json(raw: str) -> dict:
    """Pull the JSON object out of the model's reply, even if it is slightly broken."""
    text = raw.replace("```json", "").replace("```", "").strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1:
        raise ValueError("No JSON object found in model reply")
    text = text[start : end + 1] if end > start else text[start:]
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        fixed = json.loads(repair_json(text))
        if not isinstance(fixed, dict):
            raise ValueError("Repaired JSON is not an object")
        return fixed


def _tariff(data: GenAIInput) -> float:
    """INR per kWh, derived from the twin's own numbers."""
    return data.cost_inr_est / data.energy_kwh_est if data.energy_kwh_est > 0 else 0.0


def _build_recommendations(items: list[dict], data: GenAIInput) -> list[Recommendation]:
    """Turn the model's percentages into real kWh / INR using the twin's numbers."""
    parsed = []
    for it in items:
        try:
            pct = float(it.get("saving_percent", 0))
        except (TypeError, ValueError):
            pct = 0.0
        parsed.append((str(it.get("action", "")).strip(), max(0.0, min(100.0, pct))))

    parsed = [(a, p) for a, p in parsed if a]

    total = sum(p for _, p in parsed)
    if total > 100:  # savings can't exceed the room's total energy
        parsed = [(a, p * 100 / total) for a, p in parsed]

    tariff = _tariff(data)
    out = []
    for action, pct in parsed:
        kwh = data.energy_kwh_est * pct / 100
        out.append(
            Recommendation(
                action=action,
                saving_kwh=round(kwh, 2),
                saving_inr=round(kwh * tariff, 2),
            )
        )
    return out


def _fallback(data: GenAIInput, reason: str = "") -> GenAIOutput:
    """Rule-based result used if the AI call fails or rate-limits (keeps demo alive)."""
    u = data.utilisation_pct
    u_val = u if u is not None else 0.0

    if u_val < 10:
        items = [
            {"action": "Switch off lights, fans and AC; room is vacant or near-vacant. Engage occupancy sensor timeout.", "saving_percent": 42},
            {"action": "Schedule HVAC automatic setback during unallocated timetable slots.", "saving_percent": 18},
            {"action": "Dispatch BACnet command to shed unneeded peripheral socket loads.", "saving_percent": 8},
        ]
    elif u_val < 40:
        items = [
            {"action": "Light and cool only the occupied cluster zone instead of the entire room footprint.", "saving_percent": 22},
            {"action": "Raise AC thermostat set-point to 24.5 °C (ASHRAE-55 compliant eco-comfort).", "saving_percent": 12},
            {"action": "Dim perimeter lighting fixtures to leverage available ambient daylight.", "saving_percent": 8},
        ]
    else:
        items = [
            {"action": "Room is well utilized. Maintain thermostat set-point at 24 °C and maximize natural ventilation.", "saving_percent": 8},
            {"action": "Keep ceiling fans at optimal airflow speed to enhance convective cooling comfort.", "saving_percent": 6},
        ]

    src = " (figures are estimates)" if data.data_source == "estimated" else ""
    answer = ""
    if data.user_question:
        q_lower = data.user_question.lower()
        if "setpoint" in q_lower or "temp" in q_lower or "ac" in q_lower:
            answer = f"For room {data.room_id}, setting the thermostat to 24.5 °C aligns with ASHRAE 55 and can reduce HVAC cooling load by ~10-15% while sustaining occupant comfort."
        elif "cost" in q_lower or "saving" in q_lower or "inr" in q_lower:
            answer = f"The estimated running cost is INR {data.cost_inr_est:.2f} ({data.energy_kwh_est:.2f} kWh). Implementing the suggested occupancy-based set-backs could yield estimated savings of up to INR {sum(r['saving_percent'] for r in items) * data.cost_inr_est / 100:.2f} per cycle."
        else:
            answer = f"Digital Twin Advisory for {data.room_id}: Room is currently at {f'{u:.0f}%' if u is not None else 'unspecified'} seat utilization with an active energy load of {data.energy_kwh_est} kWh and {len(data.alerts)} system alert(s)."

    u_label = f"{u:.0f}%" if u is not None else "N/A"
    summary = (
        f"{data.room_id} is operating at {u_label} seat utilization, consuming approx "
        f"{data.energy_kwh_est:.3f} kWh (INR {data.cost_inr_est:.2f}, {data.co2_kg_est:.3f} kg CO2){src}. "
        f"Smart SCADA recommendations generated to optimize thermal efficiency and reduce demand."
    )

    return GenAIOutput(
        room_id=data.room_id,
        recommendations=_build_recommendations(items, data),
        answer=answer,
        summary=summary,
    )


def analyze_room(data: GenAIInput) -> GenAIOutput:
    payload = data.model_dump()
    try:
        parsed = None
        last_err = None
        for attempt in range(2):  # try twice
            try:
                raw = ask_llm(SYSTEM_PROMPT, json.dumps(payload), max_tokens=2000)
                parsed = _extract_json(raw)
                if parsed:
                    break
            except Exception as e:
                last_err = e

        if parsed is None:
            raise last_err or ValueError("Failed to retrieve valid JSON from LLM")

        recs = _build_recommendations(parsed.get("recommendations", []), data)
        if not recs:
            raise ValueError("Model returned no usable recommendations")
        return GenAIOutput(
            room_id=data.room_id,
            recommendations=recs,
            answer=str(parsed.get("answer", "")),
            summary=str(parsed.get("summary", "")),
        )
    except Exception as e:  # network error, quota limit, bad key, bad JSON, etc.
        log.warning("GenAI LLM API failed (%s), using rule-based SCADA optimization fallback", e)
        return _fallback(data, str(e))
