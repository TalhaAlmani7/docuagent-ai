import os

import httpx
from dotenv import load_dotenv

load_dotenv()

key = os.environ.get("OPENAI_API_KEY") or ""
model = os.environ.get("OPENAI_MODEL") or "gemini-3.8-flash"
base_url = os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"
url = f"{base_url}/chat/completions"

print("url:", url)
print("model:", model)

payload = {
    "model": model,
    "messages": [{"role": "user", "content": "Say hi in five words."}],
    "temperature": 0.1,
}

print("--- test 1: trust_env=False (exactly like the app) ---")
try:
    with httpx.Client(timeout=30, trust_env=False) as client:
        r = client.post(
            url,
            headers={"Authorization": f"Bearer {key}"},
            json=payload,
        )
    print("status:", r.status_code)
    print("reply:", r.text[:300])
except Exception as e:
    print("FAILED:", type(e).__name__, str(e)[:300])

print("--- test 2: trust_env=True (like the working check) ---")
try:
    r = httpx.post(
        url,
        headers={"Authorization": f"Bearer {key}"},
        json=payload,
        timeout=30,
    )
    print("status:", r.status_code)
    print("reply:", r.text[:300])
except Exception as e:
    print("FAILED:", type(e).__name__, str(e)[:300])