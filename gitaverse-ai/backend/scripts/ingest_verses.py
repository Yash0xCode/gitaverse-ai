"""
One-time script to read Gita dataset JSON files and ingest enriched verses into MongoDB.
"""

import json
import logging
import os
import sys
from typing import Any, Dict, List

from pymongo import ASCENDING, TEXT, MongoClient

# Ensure path includes backend root to locate configuration correctly
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from config import DATASETS_DIR, DATABASE_NAME, MONGODB_URI

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Specialized vocabulary tags for standard Gita topics and concepts
CATEGORY_GLOSSARY: Dict[str, List[str]] = {
    "karma-yoga": [
        "karma", "action", "work", "duty", "deeds", "fruits of action", "results",
        "selfless", "service", "attachment", "inaction", "perfection", "worker",
    ],
    "bhakti-yoga": [
        "bhakti", "devotion", "love", "surrender", "worship", "refuge", "faith",
        "devoted", "pleasing", "god", "krishna", "worshipper", "adoration",
    ],
    "jnana-yoga": [
        "jnana", "knowledge", "wisdom", "discernment", "intellect", "reason",
        "soul", "spirit", "atman", "eternal", "immortal", "truth", "realization",
    ],
    "dhyana-yoga": [
        "dhyana", "meditation", "stillness", "mind control", "peace", "calm",
        "equanimity", "yoga", "breath", "focus", "concentration", "self-control",
    ],
    "gunas": [
        "sattva", "rajas", "tamas", "purity", "passion", "ignorance", "modes",
        "nature", "qualities", "binding", "darkness", "attachments",
    ],
}

EMOTION_TAGS_MAP: Dict[str, List[str]] = {
    "confusion": [
        "confused", "dilemma", "uncertainty", "lost", "doubt", "what to do",
        "indecisive", "ignorant", "deluded", "bewildered", "directionless",
    ],
    "anxiety": [
        "fear", "tremble", "anxious", "scared", "worry", "distress",
        "fearful", "weakness", "faintheartedness", "overwhelmed", "grief",
    ],
    "grief": [
        "sorrow", "lament", "mourn", "weeping", "tears", "depressed",
        "heartbroken", "pity", "compassion", "pain", "suffering", "death",
    ],
    "peace": [
        "peace", "calm", "tranquil", "equanimity", "contentment", "joy",
        "serenity", "undisturbed", "freed", "liberated", "stillness",
    ],
    "ego": [
        "pride", "arrogance", "ego", "conceit", "jealousy", "envy",
        "anger", "wrath", "greed", "lust", "selfishness", "hypocrisy",
    ],
    "faith": [
        "faith", "trust", "refuge", "surrender", "belief", "devotion",
        "worship", "grace", "compassionate", "divine", "eternal",
    ],
}


def load_json_file(filename: str) -> List[Dict[str, Any]]:
    path = os.path.join(DATASETS_DIR, filename)
    if not os.path.exists(path):
        logger.error(f"Required dataset file not found at: {path}")
        sys.exit(1)
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def compile_search_text(
    translation: str,
    word_meanings: str,
    commentary: str,
    sanskrit: str,
    transliteration: str,
) -> str:
    """
    Assemble a comprehensive English-dominant text block for vector embeddings and search indexes.
    """
    parts = []
    if translation:
        parts.append(translation)
    if word_meanings:
        parts.append(word_meanings)
    if commentary:
        parts.append(commentary)
    if sanskrit:
        parts.append(sanskrit)
    if transliteration:
        parts.append(transliteration)
    return " ".join(parts)


def extract_tags(text: str, mapping: Dict[str, List[str]]) -> List[str]:
    clean_text = text.lower()
    return [tag for tag, keywords in mapping.items() if any(kw in clean_text for kw in keywords)]


def main():
    logger.info("Initializing GitaVerse Ingestion Pipeline...")

    verses_data = load_json_file("verse.json")
    translations_data = load_json_file("translation.json")
    commentaries_data = load_json_file("commentary.json")

    # Map translations and commentaries by verse_id for O(1) matching
    trans_map: Dict[int, List[Dict[str, Any]]] = {}
    for item in translations_data:
        trans_map.setdefault(item["verse_id"], []).append(item)

    comm_map: Dict[int, List[Dict[str, Any]]] = {}
    for item in commentaries_data:
        comm_map.setdefault(item["verse_id"], []).append(item)

    enriched_verses = []
    for item in verses_data:
        verse_id = item["id"]
        translations = trans_map.get(verse_id, [])
        commentaries = comm_map.get(verse_id, [])

        primary_translation = ""
        english_trans = [t for t in translations if t.get("language_id") == 1]
        if english_trans:
            primary_translation = max(english_trans, key=lambda t: len(t.get("description", ""))).get("description", "")

        commentary_excerpt = ""
        english_comm = [c for c in commentaries if c.get("language_id") == 1]
        if english_comm:
            commentary_excerpt = max(english_comm, key=lambda c: len(c.get("description", ""))).get("description", "")[:1000]

        word_meanings = item.get("word_meanings", "")
        sanskrit = item.get("sanskrit", "")
        transliteration = item.get("transliteration", "")

        search_text = compile_search_text(
            primary_translation, word_meanings, commentary_excerpt, sanskrit, transliteration
        )

        emotion_tags = extract_tags(search_text, EMOTION_TAGS_MAP)
        category_tags = extract_tags(search_text, CATEGORY_GLOSSARY)

        # Apply fallback category tagging based on Gita chapter focus
        if not category_tags:
            chapter = item.get("chapter_number", 0)
            if chapter in [1, 2]:
                category_tags.append("jnana-yoga")
            elif chapter in [3, 4, 5]:
                category_tags.append("karma-yoga")
            elif chapter in [6]:
                category_tags.append("dhyana-yoga")
            elif chapter in [7, 8, 9, 10, 11, 12]:
                category_tags.append("bhakti-yoga")
            else:
                category_tags.append("jnana-yoga")

        # Static keyword extraction based on token scanning
        tokens = set(
            word.lower() for word in compile_search_text(primary_translation, "", "", "", "").split()
            if len(word) > 4
        )
        keywords = sorted(list(tokens))[:15]

        enriched_verses.append({
            "_id": f"BG_{item.get('chapter_number')}_{item.get('verse_number')}",
            "verse_id": verse_id,
            "chapter": item.get("chapter_number"),
            "verse": item.get("verse_number"),
            "sanskrit": sanskrit,
            "transliteration": transliteration,
            "word_meanings": word_meanings,
            "translations": translations,
            "commentaries": commentaries,
            "emotion_tags": emotion_tags,
            "category_tags": category_tags,
            "keywords": keywords,
            "search_text": search_text,
            "embedding": [],  # Populated downstream by embedding generation script
        })

    logger.info(f"Connecting to MongoDB database at: {MONGODB_URI}")
    client = MongoClient(MONGODB_URI)
    db = client[DATABASE_NAME]
    collection = db["verses"]

    logger.info("Dropping existing collection to ensure a fresh, clean state...")
    collection.drop()

    logger.info(f"Inserting {len(enriched_verses)} enriched verses into collection...")
    collection.insert_many(enriched_verses)

    logger.info("Building MongoDB database indexes...")
    collection.create_index([("chapter", ASCENDING), ("verse", ASCENDING)], unique=True)
    collection.create_index([("search_text", TEXT)])

    logger.info("Ingestion pipeline successfully completed!")


if __name__ == "__main__":
    main()