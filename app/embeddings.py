"""DocuAgent AI — embeddings.

Default: sentence-transformers, model all-MiniLM-L6-v2, running fully
locally and free. The model is loaded lazily on first use so that
importing this module (and starting the server) never downloads
anything.

Tests: set DOCUAGENT_FAKE_EMBEDDINGS=1 to use a deterministic
hash-based embedding instead. It is not a real semantic model — it
only lets the retrieval tests run without the model — but it does
preserve the property the tests need: texts that share words score
higher than texts that share none.
"""

import hashlib

import numpy as np

from app import config
from app.textutil import tokenize

_MODEL = None
_FAKE_DIM = 128


def _fake_embed_one(text: str) -> np.ndarray:
    """Deterministic token-hash embedding, unit-normalised."""
    vec = np.zeros(_FAKE_DIM, dtype=np.float32)
    for token in tokenize(text):
        idx = int(hashlib.md5(token.encode()).hexdigest(), 16) % _FAKE_DIM
        vec[idx] += 1.0
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    return vec


def _get_model():
    global _MODEL
    if _MODEL is None:
        try:
            from sentence_transformers import SentenceTransformer

            _MODEL = SentenceTransformer(config.embedding_model_name())
        except Exception as exc:
            raise RuntimeError(
                "Could not load the embedding model "
                f"'{config.embedding_model_name()}'. It is downloaded "
                "from huggingface.co on first use, so this usually means "
                "no internet access or a proxy blocking huggingface.co. "
                "If the download fails on an XET error, try "
                "`pip uninstall hf-xet` and run again. "
                f"Original error: {exc}"
            ) from exc
    return _MODEL


def embed_texts(texts: list[str]) -> np.ndarray:
    """Embed a list of texts. Returns a (len(texts), dim) float32 array."""
    if config.use_fake_embeddings():
        return np.stack([_fake_embed_one(t) for t in texts]).astype(np.float32)
    model = _get_model()
    return np.asarray(
        model.encode(texts, normalize_embeddings=True), dtype=np.float32
    )


def embed_query(text: str) -> np.ndarray:
    return embed_texts([text])[0]


 