# DocuAgent AI — clinic document Q&A
# Python 3.11 slim. The sentence-transformers model (~90 MB) is
# downloaded on first use and cached in /app/.cache, so the first
# question takes longer than the rest.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    SENTENCE_TRANSFORMERS_HOME=/app/.cache/sentence-transformers

WORKDIR /app

# Build tools are needed for a few wheels (tokenizers, hnswlib).
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app/ ./app/
COPY docs-samples/ ./docs-samples/
COPY tests/ ./tests/

# Uploads + SQLite database live here (mount a volume to keep them).
VOLUME ["/app/data"]

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
