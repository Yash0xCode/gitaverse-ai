import os
from dotenv import load_dotenv

load_dotenv()

# Database Configurations
MONGODB_URI: str = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
DATABASE_NAME: str = os.getenv("DATABASE_NAME", "gitaverse")

# Security Configurations
JWT_SECRET: str = os.getenv("JWT_SECRET", "change-me-in-production")
OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")

# AI & Embedding Configurations
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "multi-qa-MiniLM-L6-cos-v1")
EMBEDDING_DIM: int = 384

# Vector Search Paths
FAISS_INDEX_PATH: str = os.getenv("FAISS_INDEX_PATH", "verse_index.faiss")
FAISS_IDS_PATH: str = os.getenv("FAISS_IDS_PATH", "verse_ids.npy")

# Retrieval & Ranking Tuning
FAISS_TOP_K_OVERSAMPLE: int = int(os.getenv("FAISS_TOP_K_OVERSAMPLE", "20"))
RETRIEVAL_DEFAULT_TOP_K: int = int(os.getenv("RETRIEVAL_DEFAULT_TOP_K", "5"))
RETRIEVAL_MIN_SCORE: float = float(os.getenv("RETRIEVAL_MIN_SCORE", "0.25"))

# Reranking Algorithm Weights (Sum = 1.0)
WEIGHT_SEMANTIC: float = float(os.getenv("WEIGHT_SEMANTIC", "0.60"))
WEIGHT_EMOTION: float = float(os.getenv("WEIGHT_EMOTION", "0.20"))
WEIGHT_KEYWORD: float = float(os.getenv("WEIGHT_KEYWORD", "0.10"))
WEIGHT_CHAPTER: float = float(os.getenv("WEIGHT_CHAPTER", "0.10"))

# Dataset Paths
DATASETS_DIR: str = os.getenv("DATASETS_DIR", "../datasets")