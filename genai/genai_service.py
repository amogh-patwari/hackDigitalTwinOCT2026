import json
import logging
from json_repair import repair_json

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
    """Rule-based result used if the AI call fails (keeps the demo alive)."""
    u = data.utilisation_pct
    if u < 10:
        items = [
            {"action": "Switch off lights, fans and AC; room is almost unused. Enable occupancy-based auto-off.", "saving_percent": 40},
            {"action": "Schedule equipment shutdown outside class hours.", "saving_percent": 10},
        ]
    elif u < 40:
        items = [
            {"action": "Light and cool only the occupied zones instead of the whole room.", "saving_percent": 20},
            {"action": "Raise the AC set-point to about 24 C.", "saving_percent": 8},
        ]
    else:
        items = [
            {"action": "Room is well used; keep AC at about 24 C and use daylight where possible.", "saving_percent": 8},
        ]

    src = " (figures are estimates)" if data.data_source == "estimated" else ""
    answer = ""
    if data.user_question:
        answer = "The AI service is unavailable right now, so a detailed answer could not be generated."
    return GenAIOutput(
        room_id=data.room_id,
        recommendations=_build_recommendations(items, data),
        answer=answer,
        summary=(
            f"{data.room_id} is at {u:.0f}% utilisation, using about "
            f"{data.energy_kwh_est} kWh (INR {data.cost_inr_est}, {data.co2_kg_est} kg CO2){src}. "
            "Showing rule-based suggestions."
        ),
    )


def analyze_room(data: GenAIInput) -> GenAIOutput:
    payload = data.model_dump()
    try:
        parsed = None
        last_err = None
        for attempt in range(2):  # try twice
            raw = ask_llm(SYSTEM_PROMPT, json.dumps(payload), max_tokens=4000)
            print(f"RAW MODEL REPLY (attempt {attempt + 1}):", repr(raw))
            try:
                parsed = _extract_json(raw)
                break
            except Exception as e:
                last_err = e

        if parsed is None:
            raise last_err

        recs = _build_recommendations(parsed.get("recommendations", []), data)
        if not recs:
            raise ValueError("Model returned no usable recommendations")
        return GenAIOutput(
            room_id=data.room_id,
            recommendations=recs,
            answer=str(parsed.get("answer", "")),
            summary=str(parsed.get("summary", "")),
        )
    except Exception as e:  # network error, bad key, bad JSON, etc.
        log.warning("GenAI failed, using fallback: %s", e)
        return _fallback(data, str(e))
        
