import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from routers.chat import router as chat_router
from ai.faiss_search import load_index, get_index_stats
from ai.embeddings import get_model_info

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manages eager loading of the FAISS index during startup.
    """
    logger.info("Initializing GitaVerse AI API Service...")
    try:
        load_index()
        logger.info(f"FAISS Vector Index initialized successfully: {get_index_stats()}")
    except FileNotFoundError as exc:
        logger.warning(
            f"FAISS index files not found: {exc}. "
            "Server remains healthy, but vector retrieval endpoints will yield 503 until "
            "scripts/generate_embeddings.py is executed to generate the index."
        )
    except Exception as exc:
        logger.error(f"Unexpected error loading vector index during startup: {exc}")

    yield
    logger.info("GitaVerse AI Backend shutting down.")

app = FastAPI(
    title="GitaVerse AI Core API",
    version="2.0.0",
    description="Contextual and emotionally intelligent semantic retrieval system for the Bhagavad Gita.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat_router, prefix="/api/chat", tags=["Chat & Retrieval"])

@app.get("/", tags=["Health Monitor"])
async def root():
    return {
        "service": "GitaVerse AI API Service",
        "status": "online",
        "version": "2.0.0",
    }

@app.get("/health", tags=["Health Monitor"])
async def health():
    return {
        "status": "healthy",
        "faiss": get_index_stats(),
        "embeddings": get_model_info(),
    }