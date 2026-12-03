"""DocuAgent AI — LLM layer (pluggable, no keys in code).

Backend selection, in order:
  1. OpenAI — when OPENAI_API_KEY is set (model from OPENAI_MODEL,
     default gpt-4o-mini). Needs a paid key; the user supplies it.
  2. Ollama — local and free, at OLLAMA_BASE_URL (default
     http://localhost:11434), model OLLAMA_MODEL (default llama3.1).
     Needs `ollama pull llama3.1` once, on the user's own machine.
  3. None — when no backend answers. The caller must then fall back
     to showing the retrieved passages instead of inventing an answer.

`generate()` returns (text_or_None, backend_name). It never raises:
any transport error, timeout, or bad response is a None.
"""

import httpx

from app import config

SYSTEM_PROMPT = (
    "You answer questions about a dental clinic using ONLY the passages "
    "provided. If the answer is not in the passages, say exactly: "
    "\"I couldn't find this in the clinic documents.\" "
    "Do not add facts from outside the passages. Keep the answer short."
)


def generate(prompt: str) -> tuple[str | None, str]:
    """Try OpenAI, then Ollama. Returns (answer, backend)."""
    timeout = config.llm_timeout_seconds()

    key = config.openai_api_key()
    if key:
        try:
            # trust_env=False: proxy env vars must never reroute a
            # localhost Ollama call or an OpenAI call.
            with httpx.Client(timeout=timeout, trust_env=False) as client:
                resp = client.post(
                    f"{config.openai_base_url()}/chat/completions",
                    headers={"Authorization": f"Bearer {key}"},
                    json={
                        "model": config.openai_model(),
                        "messages": [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": prompt},
                        ],
                        "temperature": 0.1,
                    },
                )
            if resp.status_code == 200:
                text = resp.json()["choices"][0]["message"]["content"].strip()
                if text:
                    return text, "openai"
        except Exception:
            pass  # fall through to Ollama

    try:
        with httpx.Client(timeout=timeout, trust_env=False) as client:
            resp = client.post(
                f"{config.ollama_base_url()}/api/generate",
                json={
                    "model": config.ollama_model(),
                    "prompt": f"{SYSTEM_PROMPT}\n\n{prompt}",
                    "stream": False,
                    "options": {"temperature": 0.1},
                },
            )
        if resp.status_code == 200:
            text = resp.json().get("response", "").strip()
            if text:
                return text, "ollama"
    except Exception:
        pass

    return None, "none"


def configured_backend() -> str:
    """Which backend *would* be tried first, without probing it."""
    if config.openai_api_key():
        return "openai"
    return "ollama"
