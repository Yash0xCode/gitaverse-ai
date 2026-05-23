"""
Metadata reranker for ranking preliminary FAISS search matches using composite domain heuristics.
"""

import logging
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Set

from ai.emotion_detector import CHAPTER_EMOTION_AFFINITY, EmotionResult
from config import WEIGHT_CHAPTER, WEIGHT_EMOTION, WEIGHT_KEYWORD, WEIGHT_SEMANTIC

logger = logging.getLogger(__name__)


@dataclass
class RankedVerse:
    verse_id: str
    chapter: int
    verse_number: int
    reference: str
    sanskrit: str
    transliteration: str
    primary_translation: str
    all_translations: List[Dict[str, Any]]
    commentaries: List[Dict[str, Any]]
    commentary_excerpt: str
    emotion_tags: List[str]
    category_tags: List[str]
    keywords: List[str]
    search_text: str
    semantic_score: float
    emotion_score: float
    keyword_score: float
    chapter_score: float
    final_score: float
    faiss_rank: int


class MetadataReranker:
    """
    Reranks FAISS matches using a composite scoring mechanism.
    Incorporates semantic, lexical, and structural domain knowledge of the Bhagavad Gita.
    """

    def rerank(
        self,
        faiss_candidates: List[Dict[str, Any]],
        verse_docs: List[Dict[str, Any]],
        emotion_result: EmotionResult,
        expanded_query: str,
        final_k: int = 5,
    ) -> List[RankedVerse]:
        if not faiss_candidates or not verse_docs:
            return []

        doc_map = {str(doc["_id"]): doc for doc in verse_docs}
        query_tokens = set(self._tokenize(expanded_query))

        ranked_results = []
        for candidate in faiss_candidates:
            verse_id = candidate["verse_id"]
            doc = doc_map.get(verse_id)

            if not doc:
                continue

            cosine_score = candidate["score"]
            emotion_score = self._compute_emotion_overlap(doc.get("emotion_tags", []), emotion_result)
            keyword_score = self._compute_keyword_overlap(
                doc.get("keywords", []) + doc.get("category_tags", []),
                query_tokens
            )
            chapter_score = self._compute_chapter_affinity(doc.get("chapter", 0), emotion_result)

            # Combined composite weight formula
            final_score = (
                WEIGHT_SEMANTIC * cosine_score
                + WEIGHT_EMOTION * emotion_score
                + WEIGHT_KEYWORD * keyword_score
                + WEIGHT_CHAPTER * chapter_score
            )

            primary_translation = self._select_best_translation(doc.get("translations", []))
            commentary_excerpt = self._extract_commentary_excerpt(doc.get("commentaries", []))
            chapter = doc.get("chapter", 0)
            verse_num = doc.get("verse", 0)

            ranked_results.append(
                RankedVerse(
                    verse_id=verse_id,
                    chapter=chapter,
                    verse_number=verse_num,
                    reference=f"BG {chapter}.{verse_num}",
                    sanskrit=doc.get("sanskrit", ""),
                    transliteration=doc.get("transliteration", ""),
                    primary_translation=primary_translation,
                    all_translations=doc.get("translations", []),
                    commentaries=doc.get("commentaries", []),
                    commentary_excerpt=commentary_excerpt,
                    emotion_tags=doc.get("emotion_tags", []),
                    category_tags=doc.get("category_tags", []),
                    keywords=doc.get("keywords", []),
                    search_text=doc.get("search_text", ""),
                    semantic_score=round(cosine_score, 4),
                    emotion_score=round(emotion_score, 4),
                    keyword_score=round(keyword_score, 4),
                    chapter_score=round(chapter_score, 4),
                    final_score=round(final_score, 4),
                    faiss_rank=candidate.get("faiss_rank", -1),
                )
            )

        ranked_results.sort(key=lambda item: item.final_score, reverse=True)
        return ranked_results[:final_k]

    @staticmethod
    def _compute_emotion_overlap(verse_emotions: List[str], emotion_result: EmotionResult) -> float:
        if not verse_emotions:
            return 0.0

        tags = set(tag.lower() for tag in verse_emotions)
        if emotion_result.primary_emotion in tags:
            return 1.0

        secondary_matches = sum(0.5 for sec in emotion_result.secondary_emotions if sec in tags)
        return min(secondary_matches, 0.80)

    @staticmethod
    def _compute_keyword_overlap(verse_keywords: List[str], query_tokens: Set[str]) -> float:
        if not verse_keywords or not query_tokens:
            return 0.0

        keywords = set(kw.lower() for kw in verse_keywords)
        intersection = keywords & query_tokens
        denominator = max(1, min(len(keywords), len(query_tokens)))
        return min(len(intersection) / denominator, 1.0)

    @staticmethod
    def _compute_chapter_affinity(chapter: int, emotion_result: EmotionResult) -> float:
        primary_emotion = emotion_result.primary_emotion
        affinity_chapters = CHAPTER_EMOTION_AFFINITY.get(primary_emotion, [])

        if not affinity_chapters:
            return 0.0

        if chapter in affinity_chapters[:2]:
            return 1.0
        if chapter in affinity_chapters[2:]:
            return 0.5

        for sec in emotion_result.secondary_emotions[:1]:
            if chapter in CHAPTER_EMOTION_AFFINITY.get(sec, [])[:2]:
                return 0.3

        return 0.0

    @staticmethod
    def _select_best_translation(translations: List[Dict[str, Any]]) -> str:
        if not translations:
            return ""

        english_matches = [
            t for t in translations
            if str(t.get("language", "")).lower() == "en" or str(t.get("language_id", "")) == "1"
        ]
        candidates = english_matches if english_matches else translations
        candidates_sorted = sorted(candidates, key=lambda t: len(t.get("description", "")), reverse=True)

        return candidates_sorted[0].get("description", "") if candidates_sorted else ""

    @staticmethod
    def _extract_commentary_excerpt(commentaries: List[Dict[str, Any]], max_chars: int = 350) -> str:
        if not commentaries:
            return ""

        english_matches = [
            c for c in commentaries
            if str(c.get("language", "")).lower() == "en" or str(c.get("language_id", "")) == "1"
        ]
        candidates = english_matches if english_matches else commentaries
        best_match = max(candidates, key=lambda c: len(c.get("description", "")), default=None)
        if not best_match:
            return ""

        text = best_match.get("description", "").strip()
        if len(text) <= max_chars:
            return text

        truncated = text[:max_chars]
        last_period = truncated.rfind(".")
        if last_period > max_chars * 0.7:
            return truncated[:last_period + 1].strip()
        return truncated.strip() + "..."

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return re.findall(r"[a-z]+", text.lower())


reranker = MetadataReranker()


def rerank_results(
    faiss_candidates: List[Dict[str, Any]],
    verse_docs: List[Dict[str, Any]],
    emotion_result: EmotionResult,
    expanded_query: str,
    final_k: int = 5,
) -> List[RankedVerse]:
    """
    Public API helper invoking the singleton metadata reranker.
    """
    return reranker.rerank(
        faiss_candidates, verse_docs, emotion_result, expanded_query, final_k
    )
