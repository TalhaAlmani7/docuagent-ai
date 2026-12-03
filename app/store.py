"""DocuAgent AI — SQLite storage.

One small database holds everything: uploaded documents, text chunks
with their embeddings, agent runs, and a log of asked questions.
SQLite is the default because the app must run with zero setup on a
laptop. The production path (Postgres + pgvector) is a deployment
choice, not a code change: the retrieval code reads chunks through
the functions in this module.
"""

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from app import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT NOT NULL UNIQUE,
    stored_path TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id INTEGER NOT NULL REFERENCES documents(id),
    chunk_index INTEGER NOT NULL,
    text TEXT NOT NULL,
    embedding BLOB,
    UNIQUE(doc_id, chunk_index)
);
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    question TEXT NOT NULL,
    status TEXT NOT NULL,
    plan TEXT,
    draft TEXT,
    final_answer TEXT,
    citations TEXT,
    error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS ask_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    sources_used TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def connect() -> sqlite3.Connection:
    path = config.db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(SCHEMA)
    conn.commit()
    return conn


# ---------------------------------------------------------------- documents

def add_document(filename: str, stored_path: str, size_bytes: int) -> dict:
    conn = connect()
    try:
        cur = conn.execute(
            "INSERT INTO documents (filename, stored_path, size_bytes, created_at)"
            " VALUES (?, ?, ?, ?)",
            (filename, stored_path, size_bytes, _now()),
        )
        conn.commit()
        return get_document(cur.lastrowid)
    finally:
        conn.close()


def get_document(doc_id: int) -> dict | None:
    conn = connect()
    try:
        row = conn.execute(
            "SELECT * FROM documents WHERE id = ?", (doc_id,)
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def get_document_by_filename(filename: str) -> dict | None:
    conn = connect()
    try:
        row = conn.execute(
            "SELECT * FROM documents WHERE filename = ?", (filename,)
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def list_documents() -> list[dict]:
    conn = connect()
    try:
        rows = conn.execute(
            "SELECT d.*, COUNT(c.id) AS chunks FROM documents d"
            " LEFT JOIN chunks c ON c.doc_id = d.id"
            " GROUP BY d.id ORDER BY d.created_at"
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


# -------------------------------------------------------------------- chunks

def embedding_to_blob(vec: np.ndarray) -> bytes:
    return np.asarray(vec, dtype=np.float32).tobytes()


def blob_to_embedding(blob: bytes | None) -> np.ndarray | None:
    if blob is None:
        return None
    return np.frombuffer(blob, dtype=np.float32)


def add_chunks(doc_id: int, texts: list[str], vectors: list[np.ndarray]) -> int:
    conn = connect()
    try:
        for i, (text, vec) in enumerate(zip(texts, vectors)):
            conn.execute(
                "INSERT OR REPLACE INTO chunks"
                " (doc_id, chunk_index, text, embedding) VALUES (?, ?, ?, ?)",
                (doc_id, i, text, embedding_to_blob(vec)),
            )
        conn.commit()
        return len(texts)
    finally:
        conn.close()


def get_all_chunks() -> list[dict]:
    """Every chunk with its document name, ordered by chunk id."""
    conn = connect()
    try:
        rows = conn.execute(
            "SELECT c.id AS chunk_id, c.doc_id, c.chunk_index, c.text,"
            " c.embedding, d.filename AS document"
            " FROM chunks c JOIN documents d ON d.id = c.doc_id"
            " ORDER BY c.id"
        ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["embedding"] = blob_to_embedding(d["embedding"])
            out.append(d)
        return out
    finally:
        conn.close()


def count_chunks() -> int:
    conn = connect()
    try:
        return conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    finally:
        conn.close()


# ---------------------------------------------------------------------- runs

def create_run(question: str) -> dict:
    run_id = uuid.uuid4().hex[:12]
    conn = connect()
    try:
        conn.execute(
            "INSERT INTO runs (id, question, status, created_at, updated_at)"
            " VALUES (?, ?, 'created', ?, ?)",
            (run_id, question, _now(), _now()),
        )
        conn.commit()
        return get_run(run_id)
    finally:
        conn.close()


def get_run(run_id: str) -> dict | None:
    conn = connect()
    try:
        row = conn.execute(
            "SELECT * FROM runs WHERE id = ?", (run_id,)
        ).fetchone()
        if not row:
            return None
        d = dict(row)
        d["citations"] = json.loads(d["citations"]) if d["citations"] else []
        return d
    finally:
        conn.close()


def update_run(run_id: str, **fields) -> dict | None:
    allowed = {"status", "plan", "draft", "final_answer", "citations", "error"}
    sets = []
    values = []
    for key, value in fields.items():
        if key not in allowed:
            continue
        if key == "citations":
            value = json.dumps(value)
        sets.append(f"{key} = ?")
        values.append(value)
    if not sets:
        return get_run(run_id)
    sets.append("updated_at = ?")
    values.append(_now())
    values.append(run_id)
    conn = connect()
    try:
        conn.execute(
            f"UPDATE runs SET {', '.join(sets)} WHERE id = ?", values
        )
        conn.commit()
        return get_run(run_id)
    finally:
        conn.close()


def list_runs(limit: int = 20) -> list[dict]:
    conn = connect()
    try:
        rows = conn.execute(
            "SELECT * FROM runs ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["citations"] = json.loads(d["citations"]) if d["citations"] else []
            out.append(d)
        return out
    finally:
        conn.close()


# --------------------------------------------------------------- ask history

def log_ask(question: str, answer: str, sources_used: list[str]) -> None:
    conn = connect()
    try:
        conn.execute(
            "INSERT INTO ask_history (question, answer, sources_used, created_at)"
            " VALUES (?, ?, ?, ?)",
            (question, answer, json.dumps(sources_used), _now()),
        )
        conn.commit()
    finally:
        conn.close()


def recent_asks(limit: int = 10) -> list[dict]:
    conn = connect()
    try:
        rows = conn.execute(
            "SELECT * FROM ask_history ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["sources_used"] = json.loads(d["sources_used"])
            out.append(d)
        return out
    finally:
        conn.close()
