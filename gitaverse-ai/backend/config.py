"""
Configuration settings for the GitaVerse AI application.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# Database
MONGODB_URI: str = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
DATABASE_NAME: str = os.getenv("DATABASE_NAME", "gitaverse")

# Security
JWT_SECRET: str = os.getenv("JWT_SECRET", "change-me-in-production")

# Gemini Guidance Layer
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
GEMINI_TEMPERATURE: float = float(os.getenv("GEMINI_TEMPERATURE", "0.7"))
GEMINI_MAX_TOKENS: int = int(os.getenv("GEMINI_MAX_TOKENS", "1500"))
LLM_ENABLED: bool = bool(os.getenv("GEMINI_API_KEY", ""))

# Text Embeddings
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "multi-qa-MiniLM-L6-cos-v1")
EMBEDDING_DIM: int = 384

# FAISS — Verse Index
FAISS_INDEX_PATH: str = os.getenv("FAISS_INDEX_PATH", "verse_index.faiss")
FAISS_IDS_PATH: str = os.getenv("FAISS_IDS_PATH", "verse_ids.npy")

# FAISS — Commentary Chunk Index
COMMENTARY_FAISS_PATH: str = os.getenv("COMMENTARY_FAISS_PATH", "commentary_index.faiss")
COMMENTARY_IDS_PATH: str = os.getenv("COMMENTARY_IDS_PATH", "commentary_ids.npy")
COMMENTARY_CHUNK_SIZE_CHARS: int = int(os.getenv("COMMENTARY_CHUNK_SIZE_CHARS", "900"))
COMMENTARY_CHUNK_OVERLAP_CHARS: int = int(os.getenv("COMMENTARY_CHUNK_OVERLAP_CHARS", "120"))
COMMENTARY_TOP_K: int = int(os.getenv("COMMENTARY_TOP_K", "4"))

# Retrieval & Reranking
FAISS_TOP_K_OVERSAMPLE: int = int(os.getenv("FAISS_TOP_K_OVERSAMPLE", "20"))
RETRIEVAL_DEFAULT_TOP_K: int = int(os.getenv("RETRIEVAL_DEFAULT_TOP_K", "5"))
RETRIEVAL_MIN_SCORE: float = float(os.getenv("RETRIEVAL_MIN_SCORE", "0.25"))

# Reranking Weights (must sum to 1.0)
WEIGHT_SEMANTIC: float = float(os.getenv("WEIGHT_SEMANTIC", "0.60"))
WEIGHT_EMOTION: float = float(os.getenv("WEIGHT_EMOTION", "0.20"))
WEIGHT_KEYWORD: float = float(os.getenv("WEIGHT_KEYWORD", "0.10"))
WEIGHT_CHAPTER: float = float(os.getenv("WEIGHT_CHAPTER", "0.10"))

# Session Memory
SESSION_TTL_SECONDS: int = int(os.getenv("SESSION_TTL_SECONDS", "1800"))
MAX_HISTORY_TURNS: int = int(os.getenv("MAX_HISTORY_TURNS", "6"))

# Datasets
DATASETS_DIR: str = os.getenv("DATASETS_DIR", "../datasets")