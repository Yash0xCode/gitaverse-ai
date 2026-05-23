"""
Async wrapper around the Gemini 2.5 Flash API using the official `google-genai` SDK.
"""

import logging
from dataclasses import dataclass
from typing import AsyncIterator, Optional

from google import genai
from google.genai import types

from config import GEMINI_API_KEY, GEMINI_MAX_TOKENS, GEMINI_MODEL, GEMINI_TEMPERATURE

logger = logging.getLogger(__name__)


@dataclass
class GeminiResponse:
    text: str
    model: str
    finish_reason: str
    prompt_tokens: Optional[int] = None


class GeminiService:
    """
    Manages the Gemini 2.5 Flash model lifecycle and exposes
    both complete and streaming generation methods using the official google-genai SDK.
    """

    def __init__(self) -> None:
        self._client: Optional[genai.Client] = None
        self._available: bool = False
        self._generation_config: Optional[types.GenerateContentConfig] = None

    async def initialize(self) -> bool:
        """
        Initialize the Gemini client.
        Called during FastAPI lifespan startup. Returns True if client is ready.
        """
        if not GEMINI_API_KEY:
            logger.warning(
                "[GeminiService] GEMINI_API_KEY not set. "
                "Guidance narrative will be disabled — add it to backend/.env "
                "to enable Gemini 2.5 Flash guidance."
            )
            self._available = False
            return False

        try:
            self._client = genai.Client(api_key=GEMINI_API_KEY)
            self._generation_config = types.GenerateContentConfig(
                temperature=GEMINI_TEMPERATURE,
                max_output_tokens=GEMINI_MAX_TOKENS,
                top_p=0.95,
                top_k=40,
                # thinking_budget=0 prevents Gemini internal reasoning tokens
                # from consuming output token budget and truncating responses.
                thinking_config=types.ThinkingConfig(thinking_budget=0),
                safety_settings=[
                    types.SafetySetting(
                        category="HARM_CATEGORY_HATE_SPEECH",
                        threshold="BLOCK_MEDIUM_AND_ABOVE",
                    ),
                    types.SafetySetting(
                        category="HARM_CATEGORY_DANGEROUS_CONTENT",
                        threshold="BLOCK_MEDIUM_AND_ABOVE",
                    ),
                    types.SafetySetting(
                        category="HARM_CATEGORY_SEXUALLY_EXPLICIT",
                        threshold="BLOCK_MEDIUM_AND_ABOVE",
                    ),
                    types.SafetySetting(
                        category="HARM_CATEGORY_HARASSMENT",
                        threshold="BLOCK_MEDIUM_AND_ABOVE",
                    ),
                ],
            )

            self._available = True
            logger.info(f"[GeminiService] Initialized with google-genai SDK. Model: {GEMINI_MODEL}")
            return True

        except Exception as exc:
            logger.error(f"[GeminiService] Initialization failed: {exc}", exc_info=True)
            self._available = False
            return False

    @property
    def is_available(self) -> bool:
        return self._available and self._client is not None

    async def generate(self, prompt: str) -> GeminiResponse:
        """
        Generate a complete guidance response.
        """
        if not self.is_available:
            raise RuntimeError("Gemini service is not available.")

        try:
            response = await self._client.aio.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
                config=self._generation_config,
            )
            text = response.text or ""
            finish_reason = "STOP"
            if response.candidates:
                finish_reason = str(response.candidates[0].finish_reason)
            usage = response.usage_metadata
            prompt_tokens = getattr(usage, "prompt_token_count", None) if usage else None
            return GeminiResponse(
                text=text,
                model=GEMINI_MODEL,
                finish_reason=finish_reason,
                prompt_tokens=prompt_tokens,
            )
        except Exception as exc:
            logger.error(f"[GeminiService] Async generate failed: {exc}", exc_info=True)
            raise

    async def stream(self, prompt: str) -> AsyncIterator[str]:
        """
        Stream guidance tokens.
        """
        if not self.is_available:
            raise RuntimeError("Gemini service is not available.")

        try:
            response_stream = await self._client.aio.models.generate_content_stream(
                model=GEMINI_MODEL,
                contents=prompt,
                config=self._generation_config,
            )
            async for chunk in response_stream:
                text = chunk.text
                if text:
                    yield text
        except Exception as exc:
            logger.error(f"[GeminiService] Async stream failed: {exc}", exc_info=True)
            raise

    def health_check(self) -> dict:
        return {
            "available": self._available,
            "model": GEMINI_MODEL if self._available else None,
            "sdk": "google-genai",
        }


gemini_service = GeminiService()
