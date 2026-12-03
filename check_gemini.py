import os

import httpx
from dotenv import load_dotenv

load_dotenv()

key = os.environ.get("OPENAI_API_KEY") or ""
model = os.environ.get("OPENAI_MODEL") or "gemini-2.5-flash"
base_url = os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"

print("key set:", bool(key), "| length:", len(key), "| starts with:", key[:4])
print("model:", model)
print("base_url:", base_url)

url = base_url.rstrip("/") + "/chat/completions"
try:
    r = httpx.post(
        url,
        headers={"Authorization": f"Bearer {key}"},
        json={
            "model": model,
            "messages": [{"role": "user", "content": "Say hi in five words."}],
            "temperature": 0.1,
        },
        timeout=30,
    )
    print("status:", r.status_code)
    print("reply:", r.text[:500])
except Exception as e:
    print("request failed:", type(e).__name__, str(e)[:200])
    print("request failed:", type(e).__name__, str(e)[:200])