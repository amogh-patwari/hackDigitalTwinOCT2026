from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from genai_service import analyze_room
from schemas import GenAIInput, GenAIOutput

app = FastAPI(title="Green Building Digital Twin - GenAI service")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/genai/analyze", response_model=GenAIOutput)
def analyze(body: GenAIInput):
    """Twin output (+ optional user_question) in, recommendations out."""
    return analyze_room(body)


@app.post("/genai/analyze-batch", response_model=list[GenAIOutput])
def analyze_batch(bodies: list[GenAIInput]):
    """Same thing for many rooms at once (e.g. a whole floor)."""
    return [analyze_room(b) for b in bodies]
