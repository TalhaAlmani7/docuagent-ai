import os

import httpx
from dotenv import load_dotenv

load_dotenv()

key = os.environ.get("OPENAI_API_KEY") or ""
r = httpx.get(
    "https://generativelanguage.googleapis.com/v1beta/models",
    headers={"x-goog-api-key": key},
    timeout=30,
)

print("status:", r.status_code)
for m in r.json().get("models", []):
    print(m["name"])