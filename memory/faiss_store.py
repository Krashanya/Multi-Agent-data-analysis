"""
Session memory (FAISS).

Stores a short text summary of each completed analysis session (filename,
shape, quality score, key findings) as an embedding, so future sessions
can search for and reference similar past analyses -- this is what lets
the app say "you analyzed a similar dataset before" across restarts.

Embeddings use a local sentence-transformers model (all-MiniLM-L6-v2)
rather than a paid embedding API -- zero cost, no extra API key needed.

Design note: this feature degrades gracefully. If faiss or
sentence-transformers fail to import (e.g. missing system deps on some
platforms), MEMORY_AVAILABLE is set False and every function becomes a
harmless no-op -- the rest of the app works normally, just without
memory. Callers should check MEMORY_AVAILABLE before showing memory UI.
"""

import os
import json
import time

try:
    import faiss
    from sentence_transformers import SentenceTransformer
    MEMORY_AVAILABLE = True
except Exception:
    MEMORY_AVAILABLE = False

_MEMORY_DIR = os.path.dirname(__file__)
INDEX_PATH = os.path.join(_MEMORY_DIR, "faiss_index.bin")
METADATA_PATH = os.path.join(_MEMORY_DIR, "session_metadata.json")
EMBED_DIM = 384  # output dimension of all-MiniLM-L6-v2

_embedder = None  # lazy singleton -- loading the model is slow, only do it once


def _get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer("all-MiniLM-L6-v2")
    return _embedder


def _load_index():
    if os.path.exists(INDEX_PATH):
        return faiss.read_index(INDEX_PATH)
    return faiss.IndexFlatL2(EMBED_DIM)


def _load_metadata() -> list[dict]:
    if os.path.exists(METADATA_PATH):
        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


def _save_metadata(metadata: list[dict]) -> None:
    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)


def save_session_summary(summary_text: str, metadata: dict) -> None:
    """Embed and persist a session summary. No-op if memory isn't available."""
    if not MEMORY_AVAILABLE:
        return
    try:
        embedder = _get_embedder()
        vector = embedder.encode([summary_text]).astype("float32")

        index = _load_index()
        index.add(vector)
        faiss.write_index(index, INDEX_PATH)

        all_metadata = _load_metadata()
        entry = dict(metadata)
        entry["summary_text"] = summary_text
        entry["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
        all_metadata.append(entry)
        _save_metadata(all_metadata)
    except Exception:
        # Memory is a nice-to-have -- never let it break the main pipeline.
        pass


def search_similar_sessions(query_text: str, top_k: int = 3) -> list[dict]:
    """Returns up to top_k past session summaries most similar to query_text,
    each with a 'distance' field (lower = more similar). [] if unavailable
    or no past sessions exist yet."""
    if not MEMORY_AVAILABLE:
        return []
    try:
        all_metadata = _load_metadata()
        if not all_metadata:
            return []

        index = _load_index()
        if index.ntotal == 0:
            return []

        embedder = _get_embedder()
        query_vector = embedder.encode([query_text]).astype("float32")
        k = min(top_k, index.ntotal, len(all_metadata))

        distances, indices = index.search(query_vector, k)

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if 0 <= idx < len(all_metadata):
                entry = dict(all_metadata[idx])
                entry["distance"] = float(dist)
                results.append(entry)
        return results
    except Exception:
        return []
