# GitaVerse AI — Emotionally Intelligent Semantic Retrieval Engine

[![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=for-the-badge&logo=fastapi)](https://fastapi.tiangolo.com)
[![MongoDB](https://img.shields.io/badge/MongoDB-4EA94B?style=for-the-badge&logo=mongodb&logoColor=white)](https://www.mongodb.com)
[![FAISS](https://img.shields.io/badge/FAISS-000000?style=for-the-badge&logo=cpu&logoColor=white)](https://github.com/facebookresearch/faiss)
[![SentenceTransformers](https://img.shields.io/badge/SentenceTransformers-8A2BE2?style=for-the-badge&logo=python&logoColor=white)](https://sbert.net)

GitaVerse AI is a production-grade, local-first RAG (Retrieval-Augmented Generation) pipeline that serves contextually and emotionally intelligent teachings from the **Bhagavad Gita**. 

Instead of traditional keyword searching or plain sentence vector lookups which struggle with existential user expressions, GitaVerse AI maps modern colloquial states (e.g. *anxiety*, *burnout*, *imposter syndrome*) to ancient philosophical topics (*dharma*, *svadharma*, *sthitaprajna*) using a **7-stage semantic RAG pipeline**.

---

## 📐 Architecture & Pipeline Flow

The system runs a **7-stage asynchronous retrieval process** to guarantee high semantic precision and under-30ms retrieval latency:

```
        User Query: "I feel confused about my career and purpose"
                                  │
                                  ▼
   1. Preprocessing       ── NFC Unicode normalisation & whitespace cleanup
                                  │
                                  ▼
   2. Emotion Detection   ── Lexicon + pattern booster maps intent to Gita emotions
                                  │
                                  ▼
   3. Query Expansion     ── Injects bridge terms (dharma, svadharma, right action)
                                  │
                                  ▼
   4. Vector Embeddings   ── batch-encode expanded query via multi-qa-MiniLM-L6-cos-v1
                                  │
                                  ▼
   5. FAISS Search        ── IndexFlatIP performs exact cosine search (top-20)
                                  │
                                  ▼
   6. DB Enrichment       ── Batch-fetches candidate translation & commentary metadata
                                  │
                                  ▼
   7. Hybrid Reranking    ── Fuses Semantic (60%), Emotion (20%), Keyword (10%),
                             & Chapter Affinity (10%) into final composite score.
                                  │
                                  ▼
                        Structured Spiritual Output
```

---

## ✨ Features

*   🧠 **Emotion-Aware Ingestion Pipeline**: Auto-tags all **701 verses** with psychological states, keywords, and chapter affinities based on the Sanskrit translations and commentaries.
*   📐 **Proper Cosine Vector Search**: Utilizes `IndexFlatIP` combined with unit-normalized vectors for mathematically sound sentence vector scoring.
*   🔗 **Vocabulary Bridging Layer**: Emotion-driven query expansion bridging contemporary struggles with classical Sanskrit concepts to maximize vector database alignment.
*   🚀 **Lightweight Multi-Signal Reranker**: Performs lightning-fast candidate rerank fusing vector cosine scores, lexicon overlap, category tags, and chapter relevance in under `25ms`.
*   🐳 **Production-Minded FastAPI Setup**: Implements non-blocking `motor` connections, eager singleton model caching during lifespan startup, and detailed vector index health diagnostics.

---

## ⚡ Setup & Installation

### Prerequisites
*   Python 3.10+
*   MongoDB running locally on port `27017`

### 1. Clone & Set Up Virtual Environment
```bash
git clone https://github.com/yourusername/gitaverse-ai.git
cd gitaverse-ai
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

### 2. Install Dependencies
```bash
cd backend
pip install -r requirements.txt
```

### 3. Configure Environment Variables
Create a `.env` file in the `backend/` directory:
```env
MONGODB_URI=mongodb://localhost:27017
DATABASE_NAME=gitaverse
EMBEDDING_MODEL=multi-qa-MiniLM-L6-cos-v1
FAISS_INDEX_PATH=verse_index.faiss
FAISS_IDS_PATH=verse_ids.npy
```

---

## 💾 Running the Ingestion & Embedding Pipeline

Before starting the server, you must ingest the raw Bhagavad Gita datasets, generate vector embeddings, and compile the FAISS index.

```bash
# Step 1: Ingest verses, tags, and commentary text into MongoDB
python scripts/ingest_verses.py

# Step 2: Encode rich search texts, persist to database, and compile the FAISS vector index
python scripts/generate_embeddings.py
```

*Note: The model (`multi-qa-MiniLM-L6-cos-v1`) will download automatically on first run (~90MB).*

---

## 🚀 Running the FastAPI Server

Start the local development server:
```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

---

## 🎯 Verification & Smoke Testing

Use our professional CLI test utility to query the running pipeline:

```bash
python smoke_test.py --query "I feel lost and confused about my future purpose" --k 3
```

### Example JSON Response Format:
```json
{
  "query": "I feel lost and confused about my future purpose",
  "emotion": {
    "primary": "confusion",
    "secondary": ["purpose"],
    "confidence": 0.546,
    "relevant_chapters": [2, 3, 18]
  },
  "expanded_query": "I feel lost and confused...",
  "results": [
    {
      "rank": 1,
      "reference": "BG 2.7",
      "sanskrit": "कार्पण्यदोषोपहतस्वभावः...",
      "primary_translation": "With my very nature, overpowered by the taint of pity, and with my mind, utterly confused as to the right action...",
      "semantic_score": 0.3999,
      "emotion_score": 1.0,
      "keyword_score": 0.1538,
      "chapter_score": 1.0,
      "final_score": 0.5553
    }
  ]
}
```

---

## 🚀 Future Roadmap

*   **Partitioned Vector Indexing**: Upgrade FAISS from `IndexFlatIP` to `IndexHNSW` or `IndexIVF` for sub-millisecond retrieval scaling on million-document datasets.
*   **Reciprocal Rank Fusion (RRF)**: Implement parallel MongoDB Full-Text search and blend lexical + vector candidate sets using RRF.
*   **Cross-Encoder Reranking**: Upgrade the composite mathematical score formula to a local neural Cross-Encoder model (e.g. `cross-encoder/ms-marco-MiniLM-L-6-v2`).
