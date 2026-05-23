"""
Utility module for generating text embeddings using SentenceTransformers.
"""

import logging
from typing import Any, Dict, List, Optional

import numpy as np
from sentence_transformers import SentenceTransformer

from config import EMBEDDING_DIM, EMBEDDING_MODEL

logger = logging.getLogger(__name__)

_model: Optional[SentenceTransformer] = None


def _load_model() -> SentenceTransformer:
    """
    Load and cache the configured SentenceTransformer model.
    Falls back to 'all-MiniLM-L6-v2' if configuration loading fails.
    """
    global _model
    if _model is None:
        try:
            logger.info(f"Initializing embedding model: {EMBEDDING_MODEL}")
            _model = SentenceTransformer(EMBEDDING_MODEL)
        except Exception as exc:
            fallback_model = "all-MiniLM-L6-v2"
            logger.warning(f"Failed to load {EMBEDDING_MODEL}: {exc}. Using fallback: {fallback_model}")
            _model = SentenceTransformer(fallback_model)
    return _model


# Eager load model during module initialization
_load_model()


def generate_embedding(text: str) -> List[float]:
    """
    Generate an L2-normalized embedding vector for a single text input.
    """
    if not text or not text.strip():
        return [0.0] * EMBEDDING_DIM

    model = _load_model()
    vector = model.encode(text, convert_to_numpy=True, normalize_embeddings=True)
    return vector.tolist()


def generate_embeddings_batch(texts: List[str], batch_size: int = 64) -> np.ndarray:
    """
    Encode a list of texts in batches. Return an L2-normalized 2D numpy array.
    """
    model = _load_model()
    safe_texts = [text if text and text.strip() else "[EMPTY]" for text in texts]

    vectors = model.encode(
        safe_texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return vectors.astype("float32")


def get_model_info() -> Dict[str, Any]:
    """
    Retrieve metadata about the loaded embedding model.
    """
    model = _load_model()
    return {
        "model_name": EMBEDDING_MODEL,
        "embedding_dim": EMBEDDING_DIM,
        "max_seq_length": getattr(model, "max_seq_length", "unknown"),
        "device": str(model.device),
    }
