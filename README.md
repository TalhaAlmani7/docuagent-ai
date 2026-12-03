# DocuAgent AI

A document Q&A system for a dental clinic: upload clinic documents,
ask questions, and get answers grounded in those documents with
citations. Built with FastAPI, hybrid retrieval (BM25 + vector search),
a LangGraph agent with a human-approval step, and an evaluation
dashboard. Flagship project for the Applied AI Engineer job hunt.

**Honest status:** this runs locally and is deployable with Docker.
The demo corpus is 5 sample documents written for this project about
a fictional clinic ("Bright Smile Dental Clinic"). It has no real
patients, no real clinic data, and no production users yet. The
production path (Postgres + pgvector, AWS ECS) is described below,
not claimed as done.

## Architecture

```
docs-samples/            5 sample clinic documents + golden.jsonl (18 Q&As)
app/
  main.py                FastAPI app: all endpoints
  config.py              all settings from env vars (no secrets in code)
  store.py               SQLite: documents, chunks, agent runs, ask history
  ingest.py              text extraction (.pdf/.txt/.md) + chunking (500/100)
  embeddings.py          sentence-transformers all-MiniLM-L6-v2 (local, free)
  retrieval.py           BM25 + vector cosine, fused with reciprocal rank fusion
  llm.py                 OpenAI (if OPENAI_API_KEY) else Ollama (local, free)
  qa.py                  the one grounded ask path: retrieve -> prompt -> answer
  agent.py               LangGraph: plan -> retrieve -> draft -> human approval -> final
  eval.py                golden-set evaluation (citation hit rate)
  dashboard.py           HTML dashboard at GET /dashboard
data/                    created on first run: documents/, docuagent.db
```

How a question is answered:

1. **Retrieve** — BM25 and vector search run over the chunks, fused
   with reciprocal rank fusion. Top 5 chunks, each with document name
   and chunk id.
2. **Answer** — the chunks are put in a prompt that forbids using
   anything outside them. OpenAI answers first if a key is set, else
   local Ollama. If no LLM is reachable, the answer is the top
   passages themselves, labelled as such.
3. **Never hallucinate** — if nothing relevant is retrieved, the
   answer is exactly: "I couldn't find this in the clinic documents."

The agent adds a human-approval gate: `POST /ask-agent` returns a
draft in `awaiting_approval` state, and nothing is final until
`POST /approve` releases it (or rejects it).

## Run it in VS Code (Windows)

```powershell
# 1. Open this folder in VS Code.
# 2. In the VS Code terminal (Ctrl + `):
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pytest -q                       # must be green
uvicorn app.main:app --reload   # open http://127.0.0.1:8000/health
```

First run notes:

- `pip install -r requirements.txt` downloads about 3 GB, mostly
  PyTorch with CUDA. On a slow connection it can take 20+ minutes.
  If the machine has no NVIDIA GPU, install the small CPU-only
  PyTorch first and the rest afterwards — the second step then skips
  the CUDA download:
  ```powershell
  pip install torch --index-url https://download.pytorch.org/whl/cpu
  pip install -r requirements.txt
  ```
- The first question downloads the embedding model (~90 MB,
  all-MiniLM-L6-v2) and caches it. That first request is slow; the
  rest are fast. If the download fails with an XET error on a
  restricted network, run `pip uninstall hf-xet` once and try again
  — the model then downloads over plain HTTPS.
- With no LLM installed, `/ask` still works: it returns the retrieved
  passages with a note that no LLM is connected.
- To get full LLM answers for free, install Ollama, then run
  `ollama pull llama3.1` once. Or set `OPENAI_API_KEY` (paid).

## API

| Method | Endpoint | What it does |
|---|---|---|
| GET | `/health` | `{"status": "ok"}` |
| GET | `/` | Service info, document/chunk counts |
| POST | `/documents` | Upload a `.pdf`, `.txt` or `.md` (multipart `file`) |
| GET | `/documents` | List uploaded documents |
| POST | `/documents/ingest-samples` | Ingest the 5 sample documents |
| POST | `/ask` | `{"question": "..."}` → answer + citations |
| POST | `/ask-agent` | Start an agent run → `run_id`, draft, `awaiting_approval` |
| POST | `/approve` | `{"run_id": "...", "approved": true/false}` |
| GET | `/runs` | Recent agent runs |
| GET | `/runs/{run_id}` | One agent run |
| GET | `/eval` | Golden-set evaluation (18 questions) |
| GET | `/dashboard` | HTML dashboard: eval summary, documents, recent questions |

Try it:

```bash
curl -X POST http://127.0.0.1:8000/documents/ingest-samples
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "How much does a root canal cost?"}'
curl http://127.0.0.1:8000/eval
```

## Environment variables

| Variable | Default | What it does |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Local Ollama server |
| `OLLAMA_MODEL` | `llama3.1` | Ollama model name |
| `OPENAI_API_KEY` | _(unset)_ | Use OpenAI instead of Ollama |
| `OPENAI_MODEL` | `gpt-4o-mini` | OpenAI model name |
| `DOCUAGENT_DATA_DIR` | `./data` | Uploads + SQLite database |
| `DOCUAGENT_EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence-transformers model |
| `DOCUAGENT_LLM_TIMEOUT` | `30` | LLM request timeout (seconds) |

No API keys, tokens or secrets live in this repo. Set them in your
environment (or a local `.env` file, which is git-ignored).

## Tests

```bash
pytest -q
```

Tests use a temporary data directory and a deterministic hash
embedding (`DOCUAGENT_FAKE_EMBEDDINGS=1`), so the suite never
downloads the model and never calls a real LLM. The LLM is stubbed
in the ask/agent tests.

## Deploy

### Docker (local)

```bash
docker compose up --build
# open http://localhost:8000/dashboard
```

Data and the downloaded model are kept in Docker volumes, so they
survive restarts. The `db` service (Postgres + pgvector) is defined
in `docker-compose.yml` under the `production` profile but is NOT
started by default — the app runs on SQLite without it. To use it:
`docker compose --profile production up --build`, then point the app
at Postgres (the retrieval code reads chunks through `app/store.py`,
so the swap is a store change, not an app rewrite).

### AWS ECS (notes, not yet done)

1. Build and push the image to ECR.
2. Run it as an ECS Fargate service (1 task, 512 MB / 0.25 vCPU is
   enough for the demo corpus; give it 2 GB if the embedding model
   loads slowly).
3. Give the task an EFS volume or an S3-backed `DOCUAGENT_DATA_DIR`
   so uploads and the SQLite file survive restarts. For real
   production traffic, move the store to RDS Postgres + pgvector
   (the `db` service in `docker-compose.yml`) instead of SQLite.
4. Put an Application Load Balancer in front, terminate TLS there,
   and set `OLLAMA_BASE_URL` to a sidecar Ollama task or use
   `OPENAI_API_KEY` from Secrets Manager — never in the image.

## Evaluation

`GET /eval` runs the 18-question golden set in `docs-samples/golden.jsonl`
through the live ask path and reports `citation_hit_rate` — the share
of questions whose expected document appears in the citations. The
dashboard at `GET /dashboard` shows the same numbers plus recent
questions. When you add a document, add at least one golden question
for it, or the eval will not cover it.

## Rules (unchanged from the plan)

- Learn → prove it in DocuAgent → then it goes on the resume. Not before.
- No fake years, employers, or skills — ever.
- No real clinic data: the corpus is sample documents only.
