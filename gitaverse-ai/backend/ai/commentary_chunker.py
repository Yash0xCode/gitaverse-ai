"""
Splits full commentaries into overlapping, semantically coherent character-bounded chunks.
"""

import logging
import re
from dataclasses import dataclass
from typing import Any, Dict, List

from config import COMMENTARY_CHUNK_OVERLAP_CHARS, COMMENTARY_CHUNK_SIZE_CHARS

logger = logging.getLogger(__name__)


@dataclass
class CommentaryChunk:
    chunk_id: str
    verse_id: str
    chapter: int
    verse_number: int
    reference: str
    author: str
    text: str
    chunk_index: int


class CommentaryChunker:
    """
    Splits commentaries of a verse document into character-bounded sentence blocks with overlap.
    """

    def __init__(
        self,
        max_chars: int = COMMENTARY_CHUNK_SIZE_CHARS,
        overlap_chars: int = COMMENTARY_CHUNK_OVERLAP_CHARS,
    ) -> None:
        self.max_chars = max_chars
        self.overlap_chars = overlap_chars
        self._sentence_splitter = re.compile(r"(?<=[.!?])\s+")

    def chunk_verse(self, verse_doc: Dict[str, Any]) -> List[CommentaryChunk]:
        """
        Extracts and chunks all English commentaries from a MongoDB verse document.
        """
        verse_id = str(verse_doc.get("_id", ""))
        chapter = verse_doc.get("chapter", 0)
        verse_number = verse_doc.get("verse", 0)
        reference = f"BG {chapter}.{verse_number}"
        commentaries = verse_doc.get("commentaries", [])

        all_chunks: List[CommentaryChunk] = []
        global_idx = 0

        for commentary in commentaries:
            if not self._is_english(commentary):
                continue

            text = (commentary.get("description") or "").strip()
            if len(text) < 80:
                continue

            author = (
                commentary.get("author_name")
                or commentary.get("author")
                or "Unknown"
            )

            text_chunks = self._split_text(text)
            for local_idx, chunk_text in enumerate(text_chunks):
                all_chunks.append(
                    CommentaryChunk(
                        chunk_id=f"{verse_id}_c{global_idx}",
                        verse_id=verse_id,
                        chapter=chapter,
                        verse_number=verse_number,
                        reference=reference,
                        author=author,
                        text=chunk_text,
                        chunk_index=local_idx,
                    )
                )
                global_idx += 1

        return all_chunks

    def _split_text(self, text: str) -> List[str]:
        """
        Split text at sentence boundaries with character overlap.
        """
        if len(text) <= self.max_chars:
            return [text]

        sentences = [s.strip() for s in self._sentence_splitter.split(text) if s.strip()]
        chunks: List[str] = []
        current_sentences: List[str] = []
        current_len = 0

        for sentence in sentences:
            sentence_len = len(sentence)

            # Flush current block when threshold size is reached
            if current_len + sentence_len > self.max_chars and current_sentences:
                chunks.append(" ".join(current_sentences))

                # Extract trailing sentences for the next chunk's overlap context
                overlap: List[str] = []
                overlap_len = 0
                for s in reversed(current_sentences):
                    if overlap_len + len(s) <= self.overlap_chars:
                        overlap.insert(0, s)
                        overlap_len += len(s)
                    else:
                        break

                current_sentences = overlap
                current_len = overlap_len

            current_sentences.append(sentence)
            current_len += sentence_len

        if current_sentences:
            chunks.append(" ".join(current_sentences))

        return chunks or [text[: self.max_chars]]

    @staticmethod
    def _is_english(commentary: Dict[str, Any]) -> bool:
        lang = str(commentary.get("language", "")).lower()
        lang_id = str(commentary.get("language_id", ""))
        return lang in ("en", "english") or lang_id == "1"


commentary_chunker = CommentaryChunker()
