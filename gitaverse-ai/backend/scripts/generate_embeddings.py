import logging
import os
import sys
import time

import numpy as np
from pymongo import MongoClient

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from config import (
    MONGODB_URI,
    DATABASE_NAME,
    EMBEDDING_DIM,
    FAISS_INDEX_PATH,
    FAISS_IDS_PATH,
)
from ai.embeddings import generate_embeddings_batch, get_model_info

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

def main():
    logger.info("Starting GitaVerse AI Embedding Generator...")
    logger.info(f"Model Specifications: {get_model_info()}")

    logger.info(f"Connecting to MongoDB: {MONGODB_URI}")
    client = MongoClient(MONGODB_URI)
    db = client[DATABASE_NAME]
    collection = db["verses"]

    verses = list(collection.find({}, {"search_text": 1, "_id": 1}))
    total_verses = len(verses)

    if total_verses == 0:
        logger.error("No verses found in MongoDB collection. Run scripts/ingest_verses.py first.")
        sys.exit(1)

    logger.info(f"Retrieved {total_verses} verses. Preparing batches...")

    texts = [v.get("search_text", "") for v in verses]
    verse_ids = [str(v["_id"]) for v in verses]

    t0 = time.perf_counter()
    embeddings = generate_embeddings_batch(texts)
    generation_time = time.perf_counter() - t0

    logger.info(f"Successfully generated embeddings in {generation_time:.2f}s ({total_verses / generation_time:.1f} verses/sec)")

    # Update MongoDB records with the new vector embeddings
    logger.info("Persisting generated vector embeddings back to MongoDB...")
    t_db = time.perf_counter()
    
    for i, verse in enumerate(verses):
        collection.update_one(
            {"_id": verse["_id"]},
            {"$set": {"embedding": embeddings[i].tolist()}}
        )
    
    db_write_time = time.perf_counter() - t_db
    logger.info(f"Successfully committed vectors to MongoDB in {db_write_time:.2f}s")

    # Build local FAISS flat index utilizing cosine similarity (Inner Product)
    logger.info("Assembling FAISS flat index structure (IndexFlatIP)...")
    t_faiss = time.perf_counter()
    
    index = faiss_index_builder(embeddings)
    faiss_time = time.perf_counter() - t_faiss

    logger.info(f"FAISS IndexFlatIP generated in {faiss_time:.2f}s")

    # Save index and ID mapping binaries to disk
    logger.info(f"Writing vector index binary directly to: {FAISS_INDEX_PATH}")
    import faiss
    faiss.write_index(index, FAISS_INDEX_PATH)

    logger.info(f"Writing ID map structure to: {FAISS_IDS_PATH}")
    np.save(FAISS_IDS_PATH, np.array(verse_ids, dtype=object))

    logger.info("Embedding generation and indexing operations successfully completed!")

def faiss_index_builder(embeddings: np.ndarray):
    """
    Builds a flat FAISS inner product index on unit normalized vectors.
    """
    import faiss
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    
    # Unit normalization guarantees that Inner Product is equivalent to Cosine Similarity
    embeddings_normalized = embeddings.copy()
    faiss.normalize_L2(embeddings_normalized)
    
    index.add(embeddings_normalized)
    return index

if __name__ == "__main__":
    main()
