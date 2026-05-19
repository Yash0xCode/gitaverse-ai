import logging
import os
import sys
import time
from typing import List, Dict, Any

import faiss
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from config import (
    FAISS_INDEX_PATH,
    FAISS_IDS_PATH,
    FAISS_TOP_K_OVERSAMPLE,
    RETRIEVAL_MIN_SCORE,
)
from ai.embeddings import generate_embedding

logger = logging.getLogger(__name__)

_index: faiss.Index | None = None
_verse_ids: np.ndarray | None = None

def load_index(index_path: str = FAISS_INDEX_PATH, ids_path: str = FAISS_IDS_PATH) -> None:
    """
    Loads the FAISS index and the corresponding verse ID mapping into memory.
    """
    global _index, _verse_ids

    if not os.path.exists(index_path) or not os.path.exists(ids_path):
        raise FileNotFoundError(
            f"FAISS index or ID file not found. Ensure you run scripts/build_faiss_index.py first."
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
    Performs vector similarity search on the query text.
    """
    query_vector = np.array([generate_embedding(query)], dtype="float32")
    return search_by_vector(query_vector, k, min_score)

def search_by_vector(
    query_vector: np.ndarray,
    k: int = FAISS_TOP_K_OVERSAMPLE,
    min_score: float = RETRIEVAL_MIN_SCORE,
) -> List[Dict[str, Any]]:
    """
    Queries the FAISS index using a pre-calculated normalized vector array.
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