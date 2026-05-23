"""
Utility script to compile or rebuild the FAISS vector index from embeddings saved in MongoDB.
"""

import argparse
import logging
import os
import sys
import time

import faiss
import numpy as np
from pymongo import MongoClient

# Ensure path includes backend root to locate configuration correctly
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from config import DATABASE_NAME, FAISS_IDS_PATH, FAISS_INDEX_PATH, MONGODB_URI

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def rebuild_index(index_type: str = "flat") -> None:
    """
    Rebuild the FAISS vector index from MongoDB-persisted embeddings.
    """
    logger.info("Initializing FAISS Vector Index Compilation Service...")
    logger.info(f"Database Target: {MONGODB_URI}")

    client = MongoClient(MONGODB_URI)
    db = client[DATABASE_NAME]
    collection = db["verses"]

    cursor = collection.find({"embedding": {"$exists": True, "$ne": []}}, {"embedding": 1, "_id": 1})
    documents = list(cursor)
    total_docs = len(documents)

    if total_docs == 0:
        logger.error(
            "No populated embedding vectors found in the database. "
            "Please run scripts/generate_embeddings.py first to generate embeddings."
        )
        sys.exit(1)

    logger.info(f"Retrieved {total_docs} vector documents from database. Constructing matrices...")

    embeddings_list = []
    verse_ids = []
    for doc in documents:
        embeddings_list.append(doc["embedding"])
        verse_ids.append(str(doc["_id"]))

    embeddings = np.array(embeddings_list, dtype="float32")
    dimension = embeddings.shape[1]

    # Enforce strict L2 normalization for accurate Cosine Similarity inner product metrics
    faiss.normalize_L2(embeddings)

    logger.info(f"Compiling vector index of type: {index_type.upper()} ({total_docs} vectors, {dimension} dim)...")
    t0 = time.perf_counter()

    if index_type == "flat":
        index = faiss.IndexFlatIP(dimension)
        index.add(embeddings)
    elif index_type == "ivf":
        # Partition-based indexing
        nlist = int(min(64, np.sqrt(total_docs)))
        quantizer = faiss.IndexFlatIP(dimension)
        index = faiss.IndexIVFFlat(quantizer, dimension, nlist, faiss.METRIC_INNER_PRODUCT)
        index.train(embeddings)
        index.add(embeddings)
        index.nprobe = int(nlist / 4)
    elif index_type == "hnsw":
        # Graph-based indexing for rapid retrieval
        index = faiss.IndexHNSWFlat(dimension, 32, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efSearch = 64
        index.hnsw.efConstruction = 64
        index.add(embeddings)
    else:
        raise ValueError(f"Invalid index type provided: {index_type}. Choose from [flat, ivf, hnsw].")

    elapsed_time = time.perf_counter() - t0
    logger.info(f"Successfully compiled index in {elapsed_time * 1000:.2f}ms")

    logger.info(f"Writing index binary block to: {FAISS_INDEX_PATH}")
    faiss.write_index(index, FAISS_INDEX_PATH)

    logger.info(f"Writing ID map structure to: {FAISS_IDS_PATH}")
    np.save(FAISS_IDS_PATH, np.array(verse_ids, dtype=object))

    logger.info("FAISS vector compilation service successfully completed!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FAISS Index Building Utility")
    parser.add_argument(
        "--type",
        choices=["flat", "ivf", "hnsw"],
        default="flat",
        help="FAISS Index algorithm structure type to build (default: flat)",
    )
    args = parser.parse_args()
    rebuild_index(args.type)
