"""
Utility module for expanding contemporary queries with classical scriptural terminology.
"""

import logging
from dataclasses import dataclass
from typing import Dict

from ai.emotion_detector import EmotionResult

logger = logging.getLogger(__name__)

# Specialized lexicon mapping emotional states to scriptural concepts and keywords
EXPANSION_LEXICON: Dict[str, Dict[str, str]] = {
    "confusion": {
        "english": "clarity direction purpose path meaning uncertain decision what to do right action discrimination discernment",
        "gita": "dharma svadharma viveka buddhi arjuna vishada yoga duty knowledge wisdom right path self-realization",
    },
    "anxiety": {
        "english": "worry fear future outcome result uncertainty control detachment peace equanimity tranquility steady mind",
        "gita": "nishkama karma action without attachment fruits of action equanimity sthitaprajna steady wisdom liberation moksha",
    },
    "grief": {
        "english": "loss sorrow mourning suffering pain death impermanent eternal soul spirit immortal rebirth liberation",
        "gita": "atman soul eternal deathless jnana wisdom moksha liberation body temporary spirit permanent consciousness",
    },
    "anger": {
        "english": "frustration resentment self-mastery control temper desire leads to anger destruction of wisdom",
        "gita": "kama krodha lobha desire anger greed enemy of wise self-control restraint senses mind intellect",
    },
    "purpose": {
        "english": "meaning role calling mission dharma duty vocation what am I here for self-realization path life",
        "gita": "svadharma one's own duty karma yoga righteous action unique purpose birth purpose of life ultimate reality",
    },
    "duty": {
        "english": "responsibility obligation action work must do role perform without attachment right action ethical",
        "gita": "karma yoga nishkama action perform duty without fruit dharma swadharma prescribed duty sacred duty",
    },
    "attachment": {
        "english": "letting go clinging desire possessiveness freedom detachment suffering comes from craving nothing is permanent",
        "gita": "vairagya renunciation tyaga detachment non-attachment maya illusion samsara cycle liberation freedom consciousness",
    },
    "guilt": {
        "english": "sin forgiveness redemption purification atone regret action consequence knowledge destroys sin surrender",
        "gita": "jnana destroys karma surrender to god all sins destroyed papa sin punya merit divine grace refuge",
    },
    "loneliness": {
        "english": "alone isolated self-contained inner self divine connection universal soul god within all beings friendship",
        "gita": "paramatma universal soul atman self within god dwells in all brahman infinite consciousness divine friend always present",
    },
    "ego": {
        "english": "pride selfishness humility surrender identity doer false self instrument of divine higher power not the doer",
        "gita": "hamkara ego ahankara false identity surrender ego instrument tool of divine I am not the doer",
    },
    "faith": {
        "english": "belief trust devotion prayer spiritual connection divine surrender let go higher power bhakti love",
        "gita": "bhakti shraddha faith devotion surrender to krishna love divine grace refuge god always with you",
    },
    "failure": {
        "english": "worthless inadequate giving up defeat loss hope courage equanimity in success and failure wisdom perspective",
        "gita": "sama success failure equanimity do not grieve wisdom in adversity eternal soul cannot be defeated courage",
    },
    "impermanence": {
        "english": "death dying mortality change time passing nothing lasts eternal soul immortal consciousness continues after death",
        "gita": "atman deathless soul never born never dies eternal body temporary spirit immortal beyond birth and death",
    },
    "peace": {
        "english": "calm stillness tranquility equanimity meditation inner peace contentment steady mind undisturbed",
        "gita": "shanti peace sthitaprajna stable wisdom dhyana meditation nirvana liberation mukti equanimous mind",
    },
    "motivation": {
        "english": "energy drive passion purpose courage action perseverance overcome obstacles right effort inspired",
        "gita": "karma yoga righteous action courage arjuna rise up do your duty warrior spirit divine mission",
    },
}


@dataclass
class ExpansionResult:
    original_query: str
    expanded_query: str
    injected_english: str
    injected_gita: str
    expansion_applied: bool


class QueryExpander:
    """
    Expands user queries to bridge contemporary expressions with scriptural semantics.
    """

    def expand(self, query: str, emotion_result: EmotionResult) -> ExpansionResult:
        primary_emotion = emotion_result.primary_emotion
        confidence = emotion_result.confidence
        expansion_set = EXPANSION_LEXICON.get(primary_emotion, {})

        # Skip expansion if the emotion is generic or classifier is uncertain
        if not expansion_set or confidence < 0.35:
            return ExpansionResult(
                original_query=query,
                expanded_query=query,
                injected_english="",
                injected_gita="",
                expansion_applied=False,
            )

        english_phrases = expansion_set.get("english", "")
        gita_vocab = expansion_set.get("gita", "") if confidence >= 0.55 else ""

        # Pull partial descriptors from primary runner-up secondary emotion
        secondary_phrases = ""
        if emotion_result.secondary_emotions:
            runner_up = emotion_result.secondary_emotions[0]
            runner_up_expansion = EXPANSION_LEXICON.get(runner_up, {})
            secondary_phrases = " ".join(runner_up_expansion.get("english", "").split()[:6])

        # Combine terms keeping the user's raw query first to preserve intent weight
        query_parts = [query]
        if english_phrases:
            query_parts.append(english_phrases)
        if secondary_phrases:
            query_parts.append(secondary_phrases)
        if gita_vocab:
            query_parts.append(gita_vocab)

        expanded_query = " ".join(query_parts)

        return ExpansionResult(
            original_query=query,
            expanded_query=expanded_query,
            injected_english=english_phrases,
            injected_gita=gita_vocab,
            expansion_applied=True,
        )


expander = QueryExpander()


def expand_query(query: str, emotion_result: EmotionResult) -> ExpansionResult:
    """
    Public API helper invoking the singleton query expander.
    """
    return expander.expand(query, emotion_result)
