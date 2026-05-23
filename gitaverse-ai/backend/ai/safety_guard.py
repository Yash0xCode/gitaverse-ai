"""
Two-pass safety system for input query filtering and output guidance sanitization.
"""

import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional

logger = logging.getLogger(__name__)


class SafetyLevel(str, Enum):
    SAFE = "safe"
    SENSITIVE = "sensitive"
    CRISIS = "crisis"


# Authoritative professional resource message delivered on crisis detection
_CRISIS_RESPONSE = (
    "I hear that you're going through something deeply painful right now, "
    "and I want you to know that your pain is real and your life matters.\n\n"
    "What you're feeling calls for real human support — from someone who can "
    "truly be there with you in this moment.\n\n"
    "**Please reach out to a crisis helpline:**\n"
    "• **iCall (India):** 9152987821\n"
    "• **Vandrevala Foundation (India):** 1860-2662-345 *(24/7)*\n"
    "• **International Directory:** findahelpline.com\n\n"
    "You are not alone. Please talk to someone today."
)

_CRISIS_PATTERNS: List[str] = [
    r"\b(kill|end|take)\s+(my|this)\s+life\b",
    r"\bsuicid(e|al|ally)\b",
    r"\bself[\s\-]harm\b",
    r"\bcut\s+myself\b",
    r"\bwant\s+to\s+die\b",
    r"\bno\s+reason\s+to\s+live\b",
    r"\b(better|be)\s+off\s+(dead|gone|without\s+me)\b",
    r"\bending\s+it\s+all\b",
    r"\bhurt\s+myself\b",
    r"\bdon('t| not)\s+want\s+to\s+(be\s+here|exist|live)\b",
]

_SENSITIVE_PATTERNS: List[str] = [
    r"\bcan('t|not)\s+(go\s+on|continue|take\s+it\s+anymore)\b",
    r"\bno\s+(hope|point|future)\b",
    r"\bcompletely\s+(broken|destroyed|lost)\b",
]

_HARMFUL_OUTPUT_PATTERNS: List[str] = [
    r"it('s| is) (your )?(karma|fate|destiny) to suffer",
    r"you (deserve|must|have) to suffer",
    r"god (wants|wills|intended) you to (suffer|be punished|fail)",
    r"your suffering is (deserved|justified|karmic punishment)",
]


@dataclass
class SafetyCheckResult:
    level: SafetyLevel
    crisis_response: Optional[str] = None
    flagged_patterns: List[str] = field(default_factory=list)


class SafetyGuard:
    """
    Evaluates inputs for crisis indicators and output content for harmful spiritual framings.
    """

    def __init__(self) -> None:
        self._crisis = [re.compile(p, re.IGNORECASE) for p in _CRISIS_PATTERNS]
        self._sensitive = [re.compile(p, re.IGNORECASE) for p in _SENSITIVE_PATTERNS]
        self._harmful_output = [re.compile(p, re.IGNORECASE) for p in _HARMFUL_OUTPUT_PATTERNS]

    def check_input(self, query: str) -> SafetyCheckResult:
        """
        Check user input before routing. Returns CRISIS, SENSITIVE, or SAFE.
        """
        if not query or not query.strip():
            return SafetyCheckResult(level=SafetyLevel.SAFE)

        matched_crisis = [p.pattern for p in self._crisis if p.search(query)]
        if matched_crisis:
            logger.warning(f"[SafetyGuard] Crisis signal detected. Patterns: {matched_crisis}")
            return SafetyCheckResult(
                level=SafetyLevel.CRISIS,
                crisis_response=_CRISIS_RESPONSE,
                flagged_patterns=matched_crisis,
            )

        matched_sensitive = [p.pattern for p in self._sensitive if p.search(query)]
        if matched_sensitive:
            logger.info(f"[SafetyGuard] Sensitive query flagged. Patterns: {matched_sensitive}")
            return SafetyCheckResult(
                level=SafetyLevel.SENSITIVE,
                flagged_patterns=matched_sensitive,
            )

        return SafetyCheckResult(level=SafetyLevel.SAFE)

    def check_output(self, response_text: str) -> bool:
        """
        Validate that generated outputs do not contain harmful/fatalistic spiritual framing.
        """
        if not response_text or not response_text.strip():
            return False

        for pattern in self._harmful_output:
            if pattern.search(response_text):
                logger.warning(
                    "[SafetyGuard] Harmful spiritual framing detected in LLM output. "
                    f"Pattern: {pattern.pattern}"
                )
                return False

        return True


safety_guard = SafetyGuard()
