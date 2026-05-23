"""
Main entry point and application lifespan setup for the GitaVerse AI API.
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from ai.embeddings import get_model_info
from ai.faiss_search import (
    get_commentary_index_stats,
    get_index_stats,
    load_commentary_index,
    load_index,
)
from ai.gemini_service import gemini_service
from routers.chat import router as chat_router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manage application lifespan.

    Executes startup sequence:
      1. Load verse FAISS index (required for core semantic search)
      2. Load commentary chunk FAISS index (optional, degrades gracefully if unbuilt)
      3. Initialize Gemini service (optional, degrades gracefully if API key is absent)
    """
    logger.info("[Startup] GitaVerse AI — Starting up...")

    try:
        load_index()
        stats = get_index_stats()
        logger.info(f"[Startup] Verse FAISS index ready: {stats}")
    except FileNotFoundError as exc:
        logger.warning(
            f"[Startup] Verse FAISS index not found: {exc}. "
            "Run scripts/generate_embeddings.py to generate it. "
            "Retrieval endpoints will return 503 until the index is built."
        )
    except Exception as exc:
        logger.error(f"[Startup] Unexpected error loading verse index: {exc}")

    try:
        load_commentary_index()
        c_stats = get_commentary_index_stats()
        if c_stats.get("loaded"):
            logger.info(f"[Startup] Commentary FAISS index ready: {c_stats}")
        else:
            logger.info(
                "[Startup] Commentary index not built yet. "
                "Run scripts/build_commentary_index.py to enable chunk retrieval."
            )
    except Exception as exc:
        logger.warning(f"[Startup] Commentary index load warning: {exc}")

    gemini_available = await gemini_service.initialize()
    if gemini_available:
        logger.info("[Startup] Gemini 2.5 Flash guidance layer: ACTIVE")
    else:
        logger.info(
            "[Startup] Gemini guidance layer: INACTIVE "
            "(set GEMINI_API_KEY in backend/.env to enable spiritual guidance)"
        )

    logger.info(f"[Startup] Embedding model: {get_model_info()}")
    logger.info("[Startup] GitaVerse AI is ready.")

    yield

    logger.info("[Shutdown] GitaVerse AI shutting down gracefully.")


app = FastAPI(
    title="GitaVerse AI — Core API",
    version="3.0.0",
    description=(
        "Retrieval + Reasoning + Guidance system for the Bhagavad Gita. "
        "Combines emotionally intelligent FAISS retrieval with Gemini 2.5 Flash "
        "to deliver grounded, contextually adaptive spiritual wisdom."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat_router, prefix="/api/chat", tags=["Guidance & Retrieval"])


@app.get("/", tags=["Health"])
async def root():
    return {
        "service": "GitaVerse AI",
        "version": "3.0.0",
        "status": "online",
        "guidance_active": gemini_service.is_available,
    }


@app.get("/health", tags=["Health"])
async def health():
    return {
        "status": "healthy",
        "verse_index": get_index_stats(),
        "commentary_index": get_commentary_index_stats(),
        "embeddings": get_model_info(),
        "gemini": gemini_service.health_check(),
    }