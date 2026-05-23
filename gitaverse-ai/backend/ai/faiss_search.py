"""
Similarity search routines using FAISS indices for verses and commentaries.
"""

import logging
import os
import time
from typing import Any, Dict, List, Optional

import faiss
import numpy as np

from ai.embeddings import generate_embedding
from config import (
    COMMENTARY_FAISS_PATH,
    COMMENTARY_IDS_PATH,
    COMMENTARY_TOP_K,
    FAISS_IDS_PATH,
    FAISS_INDEX_PATH,
    FAISS_TOP_K_OVERSAMPLE,
    RETRIEVAL_MIN_SCORE,
)

logger = logging.getLogger(__name__)

_index: Optional[faiss.Index] = None
_verse_ids: Optional[np.ndarray] = None

_commentary_index: Optional[faiss.Index] = None
_commentary_chunk_ids: Optional[np.ndarray] = None


def load_index(index_path: str = FAISS_INDEX_PATH, ids_path: str = FAISS_IDS_PATH) -> None:
    """
    Load the FAISS index and the corresponding verse ID mapping into memory.
    """
    global _index, _verse_ids

    if not os.path.exists(index_path) or not os.path.exists(ids_path):
        raise FileNotFoundError(
            "FAISS index or ID file not found. Ensure you run scripts/build_faiss_index.py first."
        )

    t0 = time.perf_counter()
    _index = faiss.read_index(index_path)
    _verse_ids = np.load(ids_path, allow_pickle=True)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    logger.info(f"Loaded FAISS index ({_index.ntotal} vectors, {_index.d} dimensions) in {elapsed_ms:.2f}ms")


def is_index_loaded() -> bool:
    return _index is not None and _verse_ids is not None


def get_index_stats() -> Dict[str, Any]:
    if not is_index_loaded():
        return {"loaded": False}
    return {
        "loaded": True,
        "total_vectors": int(_index.ntotal),
        "dimension": int(_index.d),
        "index_type": type(_index).__name__,
    }


def search_similar_verses(
    query: str,
    k: int = FAISS_TOP_K_OVERSAMPLE,
    min_score: float = RETRIEVAL_MIN_SCORE,
) -> List[Dict[str, Any]]:
    """
    Perform vector similarity search on the query text.
    """
    query_vector = np.array([generate_embedding(query)], dtype="float32")
    return search_by_vector(query_vector, k, min_score)


def search_by_vector(
    query_vector: np.ndarray,
    k: int = FAISS_TOP_K_OVERSAMPLE,
    min_score: float = RETRIEVAL_MIN_SCORE,
) -> List[Dict[str, Any]]:
    """
    Query the FAISS index using a pre-calculated normalized vector array.
    """
    global _index, _verse_ids

    if not is_index_loaded():
        load_index()

    # Defensive L2 normalization of the query vector for exact cosine similarity
    faiss.normalize_L2(query_vector)

    scores_matrix, indices_matrix = _index.search(query_vector, k)

    results = []
    for rank, (idx, score) in enumerate(zip(indices_matrix[0], scores_matrix[0]), start=1):
        if idx == -1:
            continue

        cosine_similarity = float(score)
        if cosine_similarity < min_score:
            continue

        results.append({
            "verse_id": str(_verse_ids[idx]),
            "score": round(cosine_similarity, 4),
            "faiss_rank": rank,
        })

    return results


def load_commentary_index(
    index_path: str = COMMENTARY_FAISS_PATH,
    ids_path: str = COMMENTARY_IDS_PATH,
) -> None:
    """
    Load the commentary chunk FAISS index (separate from verse index).
    Silently skips if files are absent — run build_commentary_index.py first.
    """
    global _commentary_index, _commentary_chunk_ids

    if not os.path.exists(index_path) or not os.path.exists(ids_path):
        logger.warning(
            "[FAISS] Commentary index not found. Commentary chunk retrieval will be disabled. "
            "Run scripts/build_commentary_index.py to enable it."
        )
        return

    t0 = time.perf_counter()
    _commentary_index = faiss.read_index(index_path)
    _commentary_chunk_ids = np.load(ids_path, allow_pickle=True)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    logger.info(
        f"[FAISS] Loaded commentary index "
        f"({_commentary_index.ntotal} chunks, {_commentary_index.d}d) "
        f"in {elapsed_ms:.2f}ms"
    )


def is_commentary_index_loaded() -> bool:
    return _commentary_index is not None and _commentary_chunk_ids is not None


def get_commentary_index_stats() -> Dict[str, Any]:
    if not is_commentary_index_loaded():
        return {"loaded": False}
    return {
        "loaded": True,
        "total_chunks": int(_commentary_index.ntotal),
        "dimension": int(_commentary_index.d),
    }


def search_commentary_chunks(
    query_vector: np.ndarray,
    k: int = COMMENTARY_TOP_K,
    min_score: float = 0.20,
) -> List[Dict[str, Any]]:
    """
    Search the commentary chunk FAISS index.
    Returns dicts with chunk_id and cosine similarity score.
    """
    if not is_commentary_index_loaded():
        return []

    faiss.normalize_L2(query_vector)
    scores_matrix, indices_matrix = _commentary_index.search(query_vector, k)

    results = []
    for rank, (idx, score) in enumerate(zip(indices_matrix[0], scores_matrix[0]), start=1):
        if idx == -1:
            continue
        cosine_similarity = float(score)
        if cosine_similarity < min_score:
            continue
        results.append({
            "chunk_id": str(_commentary_chunk_ids[idx]),
            "score": round(cosine_similarity, 4),
            "rank": rank,
        })

    return results