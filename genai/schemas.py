from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


class TwinOutput(BaseModel):
    """Output of the Digital Twin (this is our INPUT)."""
    room_id: str
    timestamp: str
    utilisation_pct: float
    energy_kwh_est: float
    cost_inr_est: float
    co2_kg_est: float
    alerts: list[Any] = Field(default_factory=list)
    data_source: Literal["measured", "estimated"]


class GenAIInput(TwinOutput):
    """Twin output + optional question (flat JSON, same as the contract)."""
    user_question: Optional[str] = None


class Recommendation(BaseModel):
    action: str
    saving_kwh: float
    saving_inr: float


class GenAIOutput(BaseModel):
    room_id: str
    recommendations: list[Recommendation]
    answer: str
    summary: str
