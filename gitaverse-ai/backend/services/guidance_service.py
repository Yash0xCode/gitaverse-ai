"""
Central orchestrator for the full RAG → Gemini guidance pipeline.
"""

import logging
import time
from dataclasses import dataclass
from typing import AsyncIterator, List, Optional

import numpy as np
from motor.motor_asyncio import AsyncIOMotorDatabase

from ai.embeddings import generate_embedding
from ai.faiss_search import is_commentary_index_loaded, search_commentary_chunks
from ai.gemini_service import gemini_service
from ai.prompt_builder import prompt_builder
from ai.safety_guard import SafetyLevel, safety_guard
from services.memory_service import memory_service
from services.retrieval_service import RetrievalResult, retrieval_service

logger = logging.getLogger(__name__)


@dataclass
class GuidanceResult:
    session_id: str
    retrieval: Optional[RetrievalResult]
    guidance: Optional[str]
    safety_level: str
    crisis_response: Optional[str]
    commentary_chunks_used: int
    llm_ms: float
    is_gemini_active: bool


class GuidanceService:
    """
    Orchestrates the complete Retrieval + Reasoning + Guidance pipeline.
    The existing RetrievalService is called as-is — no modifications to retrieval paths.
    Gemini synthesizes spiritual insights grounded exclusively in retrieved context.
    """

    async def guide(
        self,
        query: str,
        db: AsyncIOMotorDatabase,
        session_id: Optional[str] = None,
        top_k: int = 5,
    ) -> GuidanceResult:
        """
        Execute full pipeline (complete response, non-streaming).
        """
        # 1. Safety pre-check (crisis detection)
        safety = safety_guard.check_input(query)

        if safety.level == SafetyLevel.CRISIS:
            session = await memory_service.get_or_create(session_id)
            return GuidanceResult(
                session_id=session.session_id,
                retrieval=None,
                guidance=None,
                safety_level=SafetyLevel.CRISIS,
                crisis_response=safety.crisis_response,
                commentary_chunks_used=0,
                llm_ms=0.0,
                is_gemini_active=False,
            )

        is_sensitive = safety.level == SafetyLevel.SENSITIVE

        # 2. Retrieval (existing 7-stage pipeline)
        retrieval_result = await retrieval_service.retrieve(
            query=query, db=db, top_k=top_k
        )

        # 3. Commentary chunk retrieval (secondary FAISS search for precise context)
        commentary_chunks: List[dict] = []
        if is_commentary_index_loaded() and retrieval_result.results:
            try:
                commentary_chunks = await self._fetch_commentary_chunks(
                    query=retrieval_result.expansion.expanded_query,
                    db=db,
                )
            except Exception as exc:
                logger.warning(f"[GuidanceService] Commentary chunk retrieval failed: {exc}")

        # 4. Session memory initialization
        session = await memory_service.get_or_create(session_id)
        history = session.history_for_prompt()

        await memory_service.add_user_turn(
            session_id=session.session_id,
            content=query,
            emotion=retrieval_result.emotion.primary_emotion,
        )

        # 5. Gemini generation + safety post-check
        guidance_text: Optional[str] = None
        llm_ms = 0.0

        if not gemini_service.is_available:
            logger.info("[GuidanceService] Skipping guidance narrative: Gemini unavailable.")
        elif not retrieval_result.results:
            logger.info("[GuidanceService] Skipping guidance narrative: no verses retrieved.")
        else:
            try:
                verses_payload = self._build_verses_payload(retrieval_result)
                prompt = prompt_builder.build(
                    query=retrieval_result.processed_query,
                    primary_emotion=retrieval_result.emotion.primary_emotion,
                    verses=verses_payload,
                    commentary_chunks=commentary_chunks,
                    history=history,
                    is_sensitive=is_sensitive,
                )

                t0 = time.perf_counter()
                response = await gemini_service.generate(prompt)
                llm_ms = (time.perf_counter() - t0) * 1000

                if safety_guard.check_output(response.text):
                    guidance_text = response.text
                else:
                    logger.warning("[GuidanceService] Gemini output failed safety post-check.")

            except Exception as exc:
                logger.error(f"[GuidanceService] Gemini generation failed: {exc}", exc_info=True)

        # 6. Persist assistant turn
        if guidance_text:
            verse_refs = [v.reference for v in retrieval_result.results[:3]]
            await memory_service.add_assistant_turn(
                session_id=session.session_id,
                content=guidance_text,
                emotion=retrieval_result.emotion.primary_emotion,
                verses_cited=verse_refs,
            )

        return GuidanceResult(
            session_id=session.session_id,
            retrieval=retrieval_result,
            guidance=guidance_text,
            safety_level=safety.level,
            crisis_response=None,
            commentary_chunks_used=len(commentary_chunks),
            llm_ms=round(llm_ms, 2),
            is_gemini_active=gemini_service.is_available,
        )

    async def stream(
        self,
        query: str,
        db: AsyncIOMotorDatabase,
        session_id: Optional[str] = None,
        top_k: int = 5,
    ) -> AsyncIterator[dict]:
        """
        Streaming guidance pipeline yielding SSE-compatible events.
        """
        # 1. Safety pre-check
        safety = safety_guard.check_input(query)
        if safety.level == SafetyLevel.CRISIS:
            session = await memory_service.get_or_create(session_id)
            yield {
                "type": "crisis",
                "message": safety.crisis_response,
                "session_id": session.session_id,
            }
            return

        is_sensitive = safety.level == SafetyLevel.SENSITIVE

        # 2. Retrieval
        retrieval_result = await retrieval_service.retrieve(
            query=query, db=db, top_k=top_k
        )

        yield {
            "type": "meta",
            "emotion": retrieval_result.emotion.to_dict(),
            "expanded_query": retrieval_result.expansion.expanded_query,
            "results": self._build_verses_payload(retrieval_result),
            "pipeline_ms": retrieval_result.timings.to_dict(),
        }

        # 3. Commentary chunk retrieval
        commentary_chunks: List[dict] = []
        if is_commentary_index_loaded() and retrieval_result.results:
            try:
                commentary_chunks = await self._fetch_commentary_chunks(
                    query=retrieval_result.expansion.expanded_query, db=db
                )
            except Exception as exc:
                logger.warning(f"[GuidanceService] Commentary chunk retrieval failed: {exc}")

        # 4. Session memory update
        session = await memory_service.get_or_create(session_id)
        history = session.history_for_prompt()
        await memory_service.add_user_turn(
            session_id=session.session_id,
            content=query,
            emotion=retrieval_result.emotion.primary_emotion,
        )

        # 5. Gemini token streaming
        if not gemini_service.is_available:
            logger.info("[GuidanceService] Skipping stream: Gemini unavailable.")
            yield {"type": "done", "session_id": session.session_id, "guidance_available": False}
            return

        if not retrieval_result.results:
            logger.info("[GuidanceService] Skipping stream: no verses retrieved.")
            yield {"type": "done", "session_id": session.session_id, "guidance_available": False}
            return

        try:
            verses_payload = self._build_verses_payload(retrieval_result)
            prompt = prompt_builder.build(
                query=retrieval_result.processed_query,
                primary_emotion=retrieval_result.emotion.primary_emotion,
                verses=verses_payload,
                commentary_chunks=commentary_chunks,
                history=history,
                is_sensitive=is_sensitive,
            )

            full_text_parts = []
            async for token in gemini_service.stream(prompt):
                full_text_parts.append(token)
                yield {"type": "token", "text": token}

            full_text = "".join(full_text_parts)

            # 6. Post-generation safety check
            if not safety_guard.check_output(full_text):
                logger.warning("[GuidanceService] Streaming output failed safety post-check.")
                yield {"type": "error", "message": "Response could not be delivered safely."}
                return

            # 7. Persist assistant turn
            verse_refs = [v.reference for v in retrieval_result.results[:3]]
            await memory_service.add_assistant_turn(
                session_id=session.session_id,
                content=full_text,
                emotion=retrieval_result.emotion.primary_emotion,
                verses_cited=verse_refs,
            )

            yield {"type": "done", "session_id": session.session_id, "guidance_available": True}

        except Exception as exc:
            logger.error(f"[GuidanceService] Streaming failed: {exc}", exc_info=True)
            yield {"type": "error", "message": "Guidance generation encountered an error."}

    @staticmethod
    async def _fetch_commentary_chunks(
        query: str,
        db: AsyncIOMotorDatabase,
        top_k: int = 4,
    ) -> List[dict]:
        """
        Search commentary FAISS index and hydrate chunk metadata from MongoDB.
        """
        vector = np.array([generate_embedding(query)], dtype="float32")
        raw_hits = search_commentary_chunks(vector, k=top_k)

        if not raw_hits:
            return []

        chunk_ids = [h["chunk_id"] for h in raw_hits]
        cursor = db["commentary_chunks"].find(
            {"chunk_id": {"$in": chunk_ids}},
            {"_id": 0, "chunk_id": 1, "reference": 1, "author": 1, "text": 1},
        )

        docs = {doc["chunk_id"]: doc async for doc in cursor}
        # Return chunks in FAISS rank order
        return [docs[cid] for cid in chunk_ids if cid in docs]

    @staticmethod
    def _build_verses_payload(retrieval_result: RetrievalResult) -> List[dict]:
        """
        Convert RankedVerse objects to plain dicts for prompt injection.
        """
        return [
            {
                "reference": v.reference,
                "primary_translation": v.primary_translation,
                "commentary_excerpt": v.commentary_excerpt,
                "emotion_tags": v.emotion_tags,
                "chapter": v.chapter,
                "verse": v.verse_number,
                "sanskrit": v.sanskrit,
                "semantic_score": v.semantic_score,
                "emotion_score": v.emotion_score,
                "keyword_score": v.keyword_score,
                "chapter_score": v.chapter_score,
                "final_score": v.final_score,
            }
            for v in retrieval_result.results
        ]


guidance_service = GuidanceService()
