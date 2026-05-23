"""
In-process session memory with TTL expiry.

Stores per-session conversation turns and emotional arc to enable:
  - Multi-turn context injection into Gemini prompts
  - Emotional continuity across exchanges
  - Verse citation tracking to prevent repetition
"""

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from ai.prompt_builder import HistoryTurn
from config import MAX_HISTORY_TURNS, SESSION_TTL_SECONDS

logger = logging.getLogger(__name__)


@dataclass
class ConversationTurn:
    role: str  # "user" | "assistant"
    content: str
    emotion: str
    verses_cited: List[str] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)


@dataclass
class ConversationSession:
    session_id: str
    turns: List[ConversationTurn] = field(default_factory=list)
    emotional_arc: List[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    last_updated: float = field(default_factory=time.time)

    def is_expired(self, ttl: int = SESSION_TTL_SECONDS) -> bool:
        return (time.time() - self.last_updated) > ttl

    def touch(self) -> None:
        self.last_updated = time.time()

    def history_for_prompt(self, max_turns: int = MAX_HISTORY_TURNS) -> List[HistoryTurn]:
        """
        Return the last N turns formatted for PromptBuilder.
        """
        recent = self.turns[-max_turns:]
        return [HistoryTurn(role=t.role, content=t.content) for t in recent]

    def all_cited_verses(self) -> List[str]:
        """
        Return a flat deduplicated list of all verse references cited so far.
        """
        seen = set()
        result = []
        for turn in self.turns:
            for ref in turn.verses_cited:
                if ref not in seen:
                    seen.add(ref)
                    result.append(ref)
        return result


class SessionMemoryService:
    """
    Thread-safe, TTL-based in-process session store.
    All public methods are async to allow future Redis backend swapping without API changes.
    """

    def __init__(self) -> None:
        self._store: Dict[str, ConversationSession] = {}
        # In-memory dict is protected by an asyncio.Lock to avoid race conditions during concurrent requests
        self._lock = asyncio.Lock()

    async def get_or_create(self, session_id: Optional[str]) -> ConversationSession:
        """
        Return an existing valid session or create a new one.
        If session_id is None, a fresh UUID is generated.
        If the session is expired, it is reset.
        """
        async with self._lock:
            sid = session_id or str(uuid.uuid4())

            if sid in self._store:
                session = self._store[sid]
                if session.is_expired():
                    logger.info(f"[Memory] Session {sid[:8]}… expired — resetting.")
                    session = ConversationSession(session_id=sid)
                    self._store[sid] = session
                return session

            session = ConversationSession(session_id=sid)
            self._store[sid] = session
            logger.debug(f"[Memory] New session created: {sid[:8]}…")
            return session

    async def get(self, session_id: str) -> Optional[ConversationSession]:
        """
        Return a session if it exists and is not expired, else None.
        """
        async with self._lock:
            session = self._store.get(session_id)
            if session and not session.is_expired():
                return session
            return None

    async def delete(self, session_id: str) -> bool:
        """
        Delete a session. Return True if it existed.
        """
        async with self._lock:
            if session_id in self._store:
                del self._store[session_id]
                logger.info(f"[Memory] Session {session_id[:8]}… deleted.")
                return True
            return False

    async def add_user_turn(
        self,
        session_id: str,
        content: str,
        emotion: str,
    ) -> None:
        """
        Append a user turn to the session.
        """
        async with self._lock:
            session = self._store.get(session_id)
            if not session:
                return
            session.turns.append(
                ConversationTurn(role="user", content=content, emotion=emotion)
            )
            session.emotional_arc.append(emotion)
            session.touch()

    async def add_assistant_turn(
        self,
        session_id: str,
        content: str,
        emotion: str,
        verses_cited: Optional[List[str]] = None,
    ) -> None:
        """
        Append the assistant's guidance turn to the session.
        """
        async with self._lock:
            session = self._store.get(session_id)
            if not session:
                return
            session.turns.append(
                ConversationTurn(
                    role="assistant",
                    content=content,
                    emotion=emotion,
                    verses_cited=verses_cited or [],
                )
            )
            session.touch()

    async def purge_expired(self) -> int:
        """
        Remove all expired sessions. Return count removed.
        """
        async with self._lock:
            expired = [
                sid for sid, sess in self._store.items()
                if sess.is_expired()
            ]
            for sid in expired:
                del self._store[sid]
            if expired:
                logger.info(f"[Memory] Purged {len(expired)} expired sessions.")
            return len(expired)

    def stats(self) -> Dict:
        return {
            "active_sessions": len(self._store),
            "ttl_seconds": SESSION_TTL_SECONDS,
        }


memory_service = SessionMemoryService()
