import logging
from typing import Annotated, List, Dict

from fastapi import APIRouter, Depends, HTTPException, status
from motor.motor_asyncio import AsyncIOMotorDatabase
from pydantic import BaseModel, Field, field_validator

from database import get_db
from services.retrieval_service import retrieval_service
from ai.faiss_search import is_index_loaded
from config import RETRIEVAL_DEFAULT_TOP_K

logger = logging.getLogger(__name__)
router = APIRouter()

# ---- Request Model ----

class ChatRequest(BaseModel):
    message: str = Field(
        ...,
        min_length=2,
        max_length=500,
        description="User's query or emotional situation",
    )
    top_k: int = Field(
        default=RETRIEVAL_DEFAULT_TOP_K,
        ge=1,
        le=10,
        description="Number of verses to return",
    )

    @field_validator("message")
    @classmethod
    def message_must_not_be_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Message cannot be empty or containing only whitespace")
        return cleaned

# ---- Response Models ----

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
    query: str
    emotion: EmotionResponse
    expanded_query: str
    candidates_evaluated: int
    results: List[VerseResponse]
    pipeline_ms: Dict[str, float]

# ---- Endpoints ----

@router.post(
    "/",
    response_model=ChatResponse,
    summary="Semantic Verse Retrieval Endpoint",
    description="Processes user life situations and retrieves contextually relevant spiritual wisdom.",
)
async def chat(
    request: ChatRequest,
    db: Annotated[AsyncIOMotorDatabase, Depends(get_db)],
) -> ChatResponse:
    if not is_index_loaded():
        logger.error("FAISS index is not initialized or ready.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The semantic vector index is not ready yet. Please try again shortly."
        )

    try:
        pipeline_result = await retrieval_service.retrieve(
            query=request.message,
            db=db,
            top_k=request.top_k,
        )
    except Exception as exc:
        logger.exception(f"Retrieval service failed unexpectedly for query '{request.message}': {exc}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An internal server error occurred while retrieving spiritual verses."
        )

    formatted_verses = []
    for rank, verse in enumerate(pipeline_result.results, start=1):
        translations = [
            TranslationResponse(
                author=item.get("author", ""),
                description=item.get("description", ""),
                language=item.get("language", ""),
            )
            for item in verse.all_translations
            if item.get("description", "").strip()
        ]

        formatted_verses.append(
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

    return ChatResponse(
        query=pipeline_result.query,
        emotion=EmotionResponse(
            primary=pipeline_result.emotion.primary_emotion,
            secondary=pipeline_result.emotion.secondary_emotions,
            confidence=pipeline_result.emotion.confidence,
            relevant_chapters=pipeline_result.emotion.relevant_chapters,
        ),
        expanded_query=pipeline_result.expansion.expanded_query,
        candidates_evaluated=pipeline_result.faiss_candidates_count,
        results=formatted_verses,
        pipeline_ms=pipeline_result.timings.to_dict(),
    )