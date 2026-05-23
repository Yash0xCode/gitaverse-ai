"""
Lightweight, high-performance rule-based emotion classifier.
Matches queries against a specialized scriptural and psychological lexicon.
"""

import logging
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Pattern, Tuple

logger = logging.getLogger(__name__)

# Lexicon mapping contemporary emotional situations to themes in the Bhagavad Gita
EMOTION_LEXICON: Dict[str, List[str]] = {
    "anxiety": [
        "anxious", "anxiety", "worried", "worry", "nervous", "nervousness",
        "dread", "panic", "scared", "fear", "fearful", "afraid", "terrified",
        "uneasy", "restless", "apprehensive", "stress", "stressed", "overwhelmed",
        "uncertain", "uncertainty", "insecure", "insecurity", "paranoid",
    ],
    "grief": [
        "sad", "sadness", "grief", "grieve", "sorrow", "sorrowful", "mourn",
        "mourning", "cry", "crying", "tears", "depressed", "depression",
        "heartbroken", "heartache", "anguish", "miserable", "misery",
        "devastated", "devastation", "pain", "hurt", "suffering", "despair",
        "hopeless", "helpless", "lonely", "loneliness", "isolated",
    ],
    "confusion": [
        "confused", "confusion", "lost", "unclear", "unsure", "doubt",
        "doubtful", "uncertain", "don't know", "don't understand",
        "no direction", "no clarity", "directionless", "wandering",
        "puzzled", "bewildered", "dilemma", "torn", "indecisive",
        "paralysed", "paralyzed", "stuck", "stagnant",
    ],
    "anger": [
        "angry", "anger", "furious", "fury", "rage", "enraged", "irritated",
        "irritation", "frustrated", "frustration", "resentment", "resentful",
        "bitter", "bitterness", "hatred", "hate", "hostile", "hostility",
        "annoyed", "annoyance", "outraged", "indignant",
    ],
    "purpose": [
        "purpose", "meaning", "meaningless", "why", "reason", "direction",
        "path", "calling", "mission", "goal", "goals", "ambition", "aspiration",
        "dharma", "destiny", "fate", "identity", "who am i", "what is my purpose",
        "what should i do", "what to do",
    ],
    "duty": [
        "duty", "duties", "responsibility", "responsibilities", "obligation",
        "obliged", "role", "job", "work", "career", "profession", "task",
        "should", "must", "ought to", "have to", "expected", "commitment",
    ],
    "attachment": [
        "attached", "attachment", "possessive", "possessiveness", "desire",
        "craving", "crave", "want", "wanting", "clinging", "cling", "dependent",
        "dependence", "obsessed", "obsession", "addiction", "addicted",
        "letting go", "can't let go", "holding on",
    ],
    "guilt": [
        "guilty", "guilt", "regret", "regretful", "remorse", "remorseful",
        "ashamed", "shame", "mistake", "mistakes", "wrong", "did wrong",
        "shouldn't have", "should not have", "sinned", "sin", "blame",
        "self-blame", "blame myself",
    ],
    "loneliness": [
        "lonely", "loneliness", "alone", "isolated", "isolation", "abandoned",
        "rejection", "rejected", "unloved", "unwanted", "disconnected",
        "no one understands", "misunderstood", "alienated",
    ],
    "ego": [
        "ego", "pride", "proud", "arrogant", "arrogance", "selfish",
        "self-centered", "narcissistic", "superiority", "inferior",
        "jealous", "jealousy", "envy", "envious", "comparing",
        "comparison", "competitive", "competitiveness",
    ],
    "faith": [
        "faith", "believe", "belief", "trust", "doubt my faith",
        "losing faith", "spiritual", "spirituality", "god", "divine",
        "prayer", "devotion", "devoted", "surrender", "let go to god",
        "higher power", "universe",
    ],
    "failure": [
        "failure", "failed", "fail", "losing", "lost", "defeat", "defeated",
        "worthless", "useless", "not good enough", "inadequate", "incompetent",
        "can't do anything right", "always failing", "giving up", "give up",
        "quit", "quitting", "no hope",
    ],
    "impermanence": [
        "death", "dying", "mortality", "mortal", "finite", "end",
        "nothing lasts", "everything changes", "impermanent", "temporary",
        "loss", "losing someone", "someone died", "gone forever",
        "aging", "old age", "time passing",
    ],
    "peace": [
        "peace", "peaceful", "calm", "calmness", "tranquil", "tranquility",
        "serenity", "serene", "stillness", "quiet", "content", "contentment",
        "at ease", "relaxed", "balanced", "harmony", "equanimity",
    ],
    "motivation": [
        "motivated", "motivation", "inspired", "inspiration", "driven",
        "energy", "enthusiasm", "passion", "purpose-driven", "focused",
        "determined", "determination", "perseverance", "persistence",
        "courage", "courageous", "bold", "strength",
    ],
}

# Mapping of emotions to chapters containing relevant contextual teachings
CHAPTER_EMOTION_AFFINITY: Dict[str, List[int]] = {
    "confusion":     [2, 3, 18],
    "anxiety":       [2, 6, 12],
    "grief":         [2, 15, 18],
    "anger":         [3, 16, 2],
    "purpose":       [3, 4, 18],
    "duty":          [1, 3, 18],
    "attachment":    [2, 3, 5],
    "guilt":         [4, 9, 18],
    "loneliness":    [6, 9, 12],
    "ego":           [3, 16, 17],
    "faith":         [7, 9, 12],
    "failure":       [2, 11, 18],
    "impermanence":  [2, 8, 15],
    "peace":         [2, 5, 6],
    "motivation":    [3, 4, 11],
}

# Syntactic pattern boosters to adjust confidence scores based on personal pronoun usage
PATTERN_BOOSTERS: List[Tuple[Pattern, float]] = [
    (re.compile(r"\bi\s+feel\b", re.IGNORECASE), 0.20),
    (re.compile(r"\bi\s+am\s+(so\s+|very\s+|really\s+)?", re.IGNORECASE), 0.15),
    (re.compile(r"\bi\s+(don't|dont|do not)\s+know\b", re.IGNORECASE), 0.18),
    (re.compile(r"\bi\s+can't\b", re.IGNORECASE), 0.12),
    (re.compile(r"\bwhy\s+(am\s+i|is\s+(my|the))\b", re.IGNORECASE), 0.15),
    (re.compile(r"\bwhat\s+(is|should|must)\s+(my|i)\b", re.IGNORECASE), 0.15),
    (re.compile(r"\bhelp\s+me\b", re.IGNORECASE), 0.10),
    (re.compile(r"\bi\s+(keep|always|constantly)\b", re.IGNORECASE), 0.10),
]


@dataclass
class EmotionResult:
    primary_emotion: str
    secondary_emotions: List[str]
    confidence: float
    emotion_scores: Dict[str, float]
    relevant_chapters: List[int]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "primary": self.primary_emotion,
            "secondary": self.secondary_emotions,
            "confidence": round(self.confidence, 3),
            "relevant_chapters": self.relevant_chapters,
        }


class EmotionDetector:
    """
    High-performance rule-based emotion classifier mapping queries to scriptural concepts.
    """

    def __init__(self) -> None:
        self._compiled_patterns: Dict[str, List[Tuple[Pattern, float]]] = {}
        for emotion, keywords in EMOTION_LEXICON.items():
            patterns = []
            for keyword in keywords:
                escaped = re.escape(keyword)
                # Multi-word phrase matches carry stronger intent weight
                if " " in keyword:
                    pattern = re.compile(escaped, re.IGNORECASE)
                    weight = 1.5
                else:
                    pattern = re.compile(rf"\b{escaped}\b", re.IGNORECASE)
                    weight = 1.0
                patterns.append((pattern, weight))
            self._compiled_patterns[emotion] = patterns

    def detect(self, query: str) -> EmotionResult:
        """
        Detect primary and secondary emotions from a preprocessed query.
        """
        if not query or not query.strip():
            return self._default_result()

        query_clean = query.strip()
        raw_scores: Dict[str, float] = {}

        # Scan for vocabulary term matches
        for emotion, patterns in self._compiled_patterns.items():
            score = sum(weight for pattern, weight in patterns if pattern.search(query_clean))
            if score > 0:
                raw_scores[emotion] = score

        if not raw_scores:
            return self._default_result()

        # Apply syntactic pattern boosters
        booster_value = sum(boost for pattern, boost in PATTERN_BOOSTERS if pattern.search(query_clean))
        booster_value = min(booster_value, 0.40)  # Caps booster influence

        if booster_value > 0:
            top_emotion = max(raw_scores, key=raw_scores.__getitem__)
            raw_scores[top_emotion] += booster_value

        # Normalize outputs into confidence probabilities
        total_score = sum(raw_scores.values())
        normalized_scores = {e: round(s / total_score, 4) for e, s in raw_scores.items()}

        ranked_emotions = sorted(normalized_scores.items(), key=lambda x: x[1], reverse=True)
        primary_emotion = ranked_emotions[0][0]
        confidence = ranked_emotions[0][1]
        secondary_emotions = [e for e, _ in ranked_emotions[1:3]]

        relevant_chapters = CHAPTER_EMOTION_AFFINITY.get(primary_emotion, [2, 3, 18])

        return EmotionResult(
            primary_emotion=primary_emotion,
            secondary_emotions=secondary_emotions,
            confidence=confidence,
            emotion_scores=normalized_scores,
            relevant_chapters=relevant_chapters,
        )

    @staticmethod
    def _default_result() -> EmotionResult:
        return EmotionResult(
            primary_emotion="confusion",
            secondary_emotions=["purpose", "anxiety"],
            confidence=0.30,
            emotion_scores={"confusion": 0.30, "purpose": 0.20},
            relevant_chapters=[2, 3, 18],
        )


detector = EmotionDetector()


def detect_emotion(query: str) -> EmotionResult:
    """
    Public API helper invoking the singleton emotion detector.
    """
    return detector.detect(query)
