import logging
import time
import unicodedata
from dataclasses import dataclass

import numpy as np
from motor.motor_asyncio import AsyncIOMotorDatabase

from ai.emotion_detector import EmotionResult, detect_emotion
from ai.query_expander import ExpansionResult, expand_query
from ai.embeddings import generate_embedding
from ai.faiss_search import search_by_vector
from ai.reranker import RankedVerse, rerank_results
from config import RETRIEVAL_DEFAULT_TOP_K, FAISS_TOP_K_OVERSAMPLE

logger = logging.getLogger(__name__)

@dataclass
class PipelineTimings:
    preprocess_ms: float = 0.0
    emotion_ms: float = 0.0
    expand_ms: float = 0.0
    embed_ms: float = 0.0
    faiss_ms: float = 0.0
    mongo_ms: float = 0.0
    rerank_ms: float = 0.0
    total_ms: float = 0.0

    def to_dict(self) -> dict:
        return {k: round(v, 2) for k, v in self.__dict__.items()}

@dataclass
class RetrievalResult:
    query: str
    processed_query: str
    emotion: EmotionResult
    expansion: ExpansionResult
    faiss_candidates_count: int
    results: list[RankedVerse]
    timings: PipelineTimings

class RetrievalService:
    """
    Orchestrates the 7-step emotionally intelligent semantic retrieval pipeline:
    Preprocessing -> Emotion Classification -> Query Expansion -> Vector Generation ->
    FAISS Retrieval -> DB Enrichment -> Hybrid Metadata Reranking.
    """
    async def retrieve(
        self,
        query: str,
        db: AsyncIOMotorDatabase,
        top_k: int = RETRIEVAL_DEFAULT_TOP_K,
    ) -> RetrievalResult:
        pipeline_start = time.perf_counter()
        timings = PipelineTimings()

        # Step 1: Preprocessing
        t = time.perf_counter()
        processed_query = self._preprocess(query)
        timings.preprocess_ms = (time.perf_counter() - t) * 1000

        # Step 2: Emotion Classification
        t = time.perf_counter()
        emotion_result = detect_emotion(processed_query)
        timings.emotion_ms = (time.perf_counter() - t) * 1000

        # Step 3: Query Expansion
        t = time.perf_counter()
        expansion_result = expand_query(processed_query, emotion_result)
        timings.expand_ms = (time.perf_counter() - t) * 1000
        expanded_query = expansion_result.expanded_query

        # Step 4: Vector Embedding Generation
        t = time.perf_counter()
        query_vector_list = generate_embedding(expanded_query)
        query_vector = np.array([query_vector_list], dtype="float32")
        timings.embed_ms = (time.perf_counter() - t) * 1000

        # Step 5: FAISS Semantic Retrieval (Oversampled Candidate Fetching)
        t = time.perf_counter()
        faiss_candidates = search_by_vector(query_vector, k=FAISS_TOP_K_OVERSAMPLE)
        timings.faiss_ms = (time.perf_counter() - t) * 1000

        if not faiss_candidates:
            return RetrievalResult(
                query=query,
                processed_query=processed_query,
                emotion=emotion_result,
                expansion=expansion_result,
                faiss_candidates_count=0,
                results=[],
                timings=timings,
            )

        # Step 6: Batch Database Context Enrichment
        t = time.perf_counter()
        candidate_ids = [c["verse_id"] for c in faiss_candidates]
        cursor = db["verses"].find({"_id": {"$in": candidate_ids}}, {"embedding": 0})
        
        verse_docs = []
        async for doc in cursor:
            verse_docs.append(doc)
        timings.mongo_ms = (time.perf_counter() - t) * 1000

        # Step 7: Hybrid Reranking (Scores fusion)
        t = time.perf_counter()
        ranked_results = rerank_results(
            faiss_candidates=faiss_candidates,
            verse_docs=verse_docs,
            emotion_result=emotion_result,
            expanded_query=expanded_query,
            final_k=top_k,
        )
        timings.rerank_ms = (time.perf_counter() - t) * 1000
        timings.total_ms = (time.perf_counter() - pipeline_start) * 1000

        logger.info(f"Pipeline executed successfully in {timings.total_ms:.2f}ms")

        return RetrievalResult(
            query=query,
            processed_query=processed_query,
            emotion=emotion_result,
            expansion=expansion_result,
            faiss_candidates_count=len(faiss_candidates),
            results=ranked_results,
            timings=timings,
        )

    @staticmethod
    def _preprocess(query: str) -> str:
        """
        Cleans and normalizes unicode representations and whitespace characters.
        """
        if not query:
            return ""
        normalized = unicodedata.normalize("NFC", query)
        sanitized = "".join(char for char in normalized if unicodedata.category(char)[0] != "C")
        collapsed_spaces = " ".join(sanitized.split())
        return collapsed_spaces.strip()

# Shared stateless singleton instance
retrieval_service = RetrievalService()
