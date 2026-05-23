"""
HTTP routes for the GitaVerse AI guidance system.
"""

import json
import logging
from typing import Annotated, List, Optional

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from motor.motor_asyncio import AsyncIOMotorDatabase
from pydantic import BaseModel, Field, field_validator

from ai.faiss_search import (
    get_commentary_index_stats,
    get_index_stats,
    is_index_loaded,
)
from ai.gemini_service import gemini_service
from database import get_db
from services.guidance_service import guidance_service
from services.memory_service import memory_service
from config import RETRIEVAL_DEFAULT_TOP_K

logger = logging.getLogger(__name__)
router = APIRouter()


class ChatRequest(BaseModel):
    message: str = Field(
        ...,
        min_length=2,
        max_length=500,
        description="User's query or emotional situation",
    )
    session_id: Optional[str] = Field(
        default=None,
        description="Session ID for multi-turn memory. Omit to start a new session.",
    )
    top_k: int = Field(
        default=RETRIEVAL_DEFAULT_TOP_K,
        ge=1,
        le=10,
        description="Number of verses to retrieve",
    )

    @field_validator("message")
    @classmethod
    def message_must_not_be_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Message cannot be empty or whitespace only.")
        return cleaned


class TranslationResponse(BaseModel):
    author: str
    description: str
    language: str


class VerseResponse(BaseModel):
    rank: int
    reference: str
    chapter: int
    verse: int
    sanskrit: str
    transliteration: str
    primary_translation: str
    commentary_excerpt: str
    emotion_tags: List[str]
    category_tags: List[str]
    all_translations: List[TranslationResponse]
    semantic_score: float
    emotion_score: float
    keyword_score: float
    chapter_score: float
    final_score: float


class EmotionResponse(BaseModel):
    primary: str
    secondary: List[str]
    confidence: float
    relevant_chapters: List[int]


class ChatResponse(BaseModel):
    session_id: str
    query: str
    emotion: EmotionResponse
    expanded_query: str
    candidates_evaluated: int
    results: List[VerseResponse]
    guidance: Optional[str] = None
    guidance_available: bool
    safety_level: str
    crisis_response: Optional[str] = None
    commentary_chunks_used: int
    pipeline_ms: dict
    llm_ms: float


def _guard_faiss() -> None:
    if not is_index_loaded():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The semantic vector index is not ready. Please try again shortly.",
        )


def _format_verses(results) -> List[VerseResponse]:
    formatted = []
    for rank, verse in enumerate(results, start=1):
        translations = [
            TranslationResponse(
                author=item.get("author", ""),
                description=item.get("description", ""),
                language=item.get("language", ""),
            )
            for item in verse.all_translations
            if item.get("description", "").strip()
        ]
        formatted.append(
            VerseResponse(
                rank=rank,
                reference=verse.reference,
                chapter=verse.chapter,
                verse=verse.verse_number,
                sanskrit=verse.sanskrit,
                transliteration=verse.transliteration,
                primary_translation=verse.primary_translation,
                commentary_excerpt=verse.commentary_excerpt,
                emotion_tags=verse.emotion_tags,
                category_tags=verse.category_tags,
                all_translations=translations,
                semantic_score=verse.semantic_score,
                emotion_score=verse.emotion_score,
                keyword_score=verse.keyword_score,
                chapter_score=verse.chapter_score,
                final_score=verse.final_score,
            )
        )
    return formatted


@router.post(
    "/",
    response_model=ChatResponse,
    summary="Full Guidance Endpoint",
    description=(
        "Runs the complete RAG → Gemini pipeline. Returns retrieved verses + "
        "an emotionally adaptive guidance narrative synthesized by Gemini 2.5 Flash. "
        "Gemini field is null if the API key is not configured — retrieval still works."
    ),
)
async def chat(
    request: ChatRequest,
    db: Annotated[AsyncIOMotorDatabase, Depends(get_db)],
) -> ChatResponse:
    _guard_faiss()

    try:
        result = await guidance_service.guide(
            query=request.message,
            db=db,
            session_id=request.session_id,
            top_k=request.top_k,
        )
    except Exception as exc:
        logger.exception(f"GuidanceService failed for query '{request.message}': {exc}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An internal error occurred. Please try again.",
        )

    # Short-circuit on crisis detection to prevent routing to LLM/retrieval pipeline
    if result.safety_level == "crisis":
        return ChatResponse(
            session_id=result.session_id,
            query=request.message,
            emotion=EmotionResponse(primary="crisis", secondary=[], confidence=1.0, relevant_chapters=[]),
            expanded_query=request.message,
            candidates_evaluated=0,
            results=[],
            guidance=None,
            guidance_available=False,
            safety_level=result.safety_level,
            crisis_response=result.crisis_response,
            commentary_chunks_used=0,
            pipeline_ms={},
            llm_ms=0.0,
        )

    retrieval = result.retrieval
    formatted_verses = _format_verses(retrieval.results)

    timings = retrieval.timings.to_dict()
    timings["llm_ms"] = result.llm_ms

    return ChatResponse(
        session_id=result.session_id,
        query=retrieval.query,
        emotion=EmotionResponse(
            primary=retrieval.emotion.primary_emotion,
            secondary=retrieval.emotion.secondary_emotions,
            confidence=retrieval.emotion.confidence,
            relevant_chapters=retrieval.emotion.relevant_chapters,
        ),
        expanded_query=retrieval.expansion.expanded_query,
        candidates_evaluated=retrieval.faiss_candidates_count,
        results=formatted_verses,
        guidance=result.guidance,
        guidance_available=result.guidance is not None,
        safety_level=result.safety_level,
        crisis_response=None,
        commentary_chunks_used=result.commentary_chunks_used,
        pipeline_ms=timings,
        llm_ms=result.llm_ms,
    )


@router.post(
    "/stream",
    summary="Streaming Guidance Endpoint",
    description=(
        "SSE streaming endpoint. Emits: metadata event (verses) immediately, "
        "then token events as Gemini generates, then a done event. "
        "Content-Type: text/event-stream."
    ),
)
async def chat_stream(
    request: ChatRequest,
    db: Annotated[AsyncIOMotorDatabase, Depends(get_db)],
) -> StreamingResponse:
    _guard_faiss()

    async def event_generator():
        try:
            async for event in guidance_service.stream(
                query=request.message,
                db=db,
                session_id=request.session_id,
                top_k=request.top_k,
            ):
                yield f"data: {json.dumps(event)}\n\n"
        except Exception as exc:
            logger.exception(f"Streaming failed: {exc}")
            error_event = {"type": "error", "message": "Streaming encountered an error."}
            yield f"data: {json.dumps(error_event)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",  # Prevent buffering by intermediate proxies (e.g. Nginx)
        },
    )


@router.get(
    "/session/{session_id}",
    summary="Get Session Memory",
    description="Returns conversation history and emotional arc for a session.",
)
async def get_session(session_id: str):
    session = await memory_service.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found or expired.")

    return {
        "session_id": session.session_id,
        "turn_count": len(session.turns),
        "emotional_arc": session.emotional_arc,
        "verses_cited": session.all_cited_verses(),
        "created_at": session.created_at,
        "last_updated": session.last_updated,
        "turns": [
            {
                "role": t.role,
                "content": t.content[:200] + "…" if len(t.content) > 200 else t.content,
                "emotion": t.emotion,
                "verses_cited": t.verses_cited,
            }
            for t in session.turns
        ],
    }


@router.delete(
    "/session/{session_id}",
    summary="Clear Session Memory",
    description="Deletes a session and all its conversation history.",
)
async def delete_session(session_id: str):
    deleted = await memory_service.delete(session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Session not found.")
    return {"deleted": True, "session_id": session_id}


@router.get(
    "/health",
    summary="Guidance System Health",
    description="Returns FAISS index, commentary index, and Gemini availability.",
)
async def guidance_health():
    return {
        "verse_index": get_index_stats(),
        "commentary_index": get_commentary_index_stats(),
        "gemini": gemini_service.health_check(),
        "memory": memory_service.stats(),
    }