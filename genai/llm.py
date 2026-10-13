import os
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

# Check for .env in current dir, parent dir, or genai dir
_candidates = [
    Path(__file__).resolve().parent / ".env",
    Path(__file__).resolve().parent / "env",
    Path.cwd() / ".env",
    Path(__file__).resolve().parent.parent / ".env",
]
for p in _candidates:
    if p.is_file():
        load_dotenv(p)
        break


def get_client() -> OpenAI:
    api_key = os.getenv("LLM_API_KEY", "")
    base_url = os.getenv("LLM_BASE_URL") or None
    return OpenAI(
        api_key=api_key or "missing-key",
        base_url=base_url,
    )


def ask_llm(system: str, content: str, max_tokens: int = 1000) -> str:
    model = os.getenv("LLM_MODEL", "gpt-4o-mini")
    client = get_client()
    resp = client.chat.completions.create(
        model=model,
        max_tokens=max_tokens,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": content},
        ],
    )
    return resp.choices[0].message.content or ""
