"""
Reads verse documents from MongoDB, chunks English commentaries, and compiles a FAISS index.
"""

import asyncio
import logging
import os
import sys
import time

import faiss
import numpy as np
from motor.motor_asyncio import AsyncIOMotorClient
from tqdm import tqdm

# Ensure path includes backend root to locate configuration correctly
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from ai.commentary_chunker import commentary_chunker
from ai.embeddings import generate_embeddings_batch
from config import (
    COMMENTARY_FAISS_PATH,
    COMMENTARY_IDS_PATH,
    DATABASE_NAME,
    EMBEDDING_DIM,
    MONGODB_URI,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


async def build_commentary_index() -> None:
    client = AsyncIOMotorClient(MONGODB_URI)
    db = client[DATABASE_NAME]

    logger.info("Fetching all verse documents from MongoDB…")
    t0 = time.perf_counter()
    cursor = db["verses"].find({}, {"embedding": 0})
    verse_docs = [doc async for doc in cursor]
    logger.info(f"Loaded {len(verse_docs)} verse documents in {(time.perf_counter()-t0)*1000:.0f}ms")

    if not verse_docs:
        logger.error("No verse documents found. Run ingest_verses.py first.")
        return

    logger.info("Chunking commentaries…")
    all_chunks = []
    for doc in tqdm(verse_docs, desc="Chunking verses"):
        chunks = commentary_chunker.chunk_verse(doc)
        all_chunks.extend(chunks)

    logger.info(f"Generated {len(all_chunks)} commentary chunks from {len(verse_docs)} verses.")

    if not all_chunks:
        logger.error("No English commentaries found to chunk. Check your ingested data.")
        return

    logger.info("Upserting commentary chunks into MongoDB collection 'commentary_chunks'…")
    await db["commentary_chunks"].drop()
    chunk_docs = [
        {
            "chunk_id":     c.chunk_id,
            "verse_id":     c.verse_id,
            "chapter":      c.chapter,
            "verse_number": c.verse_number,
            "reference":    c.reference,
            "author":       c.author,
            "text":         c.text,
            "chunk_index":  c.chunk_index,
        }
        for c in all_chunks
    ]
    result = await db["commentary_chunks"].insert_many(chunk_docs)
    logger.info(f"Inserted {len(result.inserted_ids)} chunks into MongoDB.")

    # Index creation for fast metadata hydration
    await db["commentary_chunks"].create_index("chunk_id", unique=True)
    logger.info("Created unique index on 'chunk_id'.")

    logger.info("Generating embeddings for all chunks…")
    texts = [c.text for c in all_chunks]
    chunk_ids = [c.chunk_id for c in all_chunks]

    batch_size = 128
    all_vectors = []
    for i in tqdm(range(0, len(texts), batch_size), desc="Embedding chunks"):
        batch = texts[i: i + batch_size]
        vectors = generate_embeddings_batch(batch, batch_size=batch_size)
        all_vectors.append(vectors)

    embeddings = np.vstack(all_vectors).astype("float32")
    logger.info(f"Embeddings shape: {embeddings.shape}")

    logger.info("Normalizing vectors and building FAISS IndexFlatIP…")
    faiss.normalize_L2(embeddings)
    index = faiss.IndexFlatIP(EMBEDDING_DIM)
    index.add(embeddings)
    logger.info(f"FAISS index contains {index.ntotal} vectors.")

    faiss.write_index(index, COMMENTARY_FAISS_PATH)
    np.save(COMMENTARY_IDS_PATH, np.array(chunk_ids, dtype=object))
    logger.info(f"Saved commentary FAISS index → {COMMENTARY_FAISS_PATH}")
    logger.info(f"Saved chunk IDs → {COMMENTARY_IDS_PATH}")

    client.close()
    total_ms = (time.perf_counter() - t0) * 1000
    logger.info(f"Commentary index build complete in {total_ms/1000:.1f}s")
    logger.info(
        f"Summary: {len(verse_docs)} verses → "
        f"{len(all_chunks)} chunks → FAISS index ready."
    )


if __name__ == "__main__":
    asyncio.run(build_commentary_index())
