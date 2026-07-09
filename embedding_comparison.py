"""
Compares two embedding approaches on the same test set:
1. Gemini's text-embedding-004 (API-based)
2. A local sentence-transformers model (free, no API calls, offline)

Reports retrieval hit-rate and latency for each — a genuine tradeoff
comparison for your project report.

Note: requires `pip install sentence-transformers` for option 2.

Run:
    python eval/embedding_comparison.py
"""

import json
import os
import sys
import time
import csv

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import faiss

from pdf_assistant.pdf_processor import extract_text_from_pdf
from pdf_assistant.chunking import chunk_pages
from pdf_assistant.gemini_client import embed_batch, embed_text
from pdf_assistant.config import settings
from run_evaluation import score_retrieval, TEST_PDF_PATH, TEST_SET_PATH

RESULTS_CSV = os.path.join(os.path.dirname(__file__), "embedding_comparison_results.csv")


def build_faiss_index(vectors):
    dim = vectors.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(vectors)
    return index


def evaluate_embedding_approach(name, embed_fn_batch, embed_fn_query, chunks, test_set):
    print(f"\n--- {name} ---")
    start = time.time()
    texts = [c["text"] for c in chunks]
    vectors = np.array(embed_fn_batch(texts), dtype="float32")
    index_build_time = time.time() - start

    index = build_faiss_index(vectors)

    hits = 0
    query_times = []
    for item in test_set:
        q_start = time.time()
        q_vector = np.array([embed_fn_query(item["question"])], dtype="float32")
        _, indices = index.search(q_vector, settings.top_k)
        query_times.append(time.time() - q_start)

        retrieved_texts = [chunks[i]["text"] for i in indices[0] if i != -1]
        if score_retrieval(retrieved_texts, item["expected_keywords"]):
            hits += 1

    hit_rate = hits / len(test_set)
    avg_query_time = sum(query_times) / len(query_times)

    print(f"    hit_rate={hit_rate:.1%}  index_build_time={index_build_time:.2f}s  "
          f"avg_query_time={avg_query_time*1000:.1f}ms")

    return {
        "approach": name,
        "hit_rate": hit_rate,
        "index_build_time_sec": round(index_build_time, 2),
        "avg_query_time_ms": round(avg_query_time * 1000, 1),
    }


def main():
    with open(TEST_SET_PATH, "r", encoding="utf-8") as f:
        test_set = json.load(f)

    pages = extract_text_from_pdf(TEST_PDF_PATH)
    chunks = chunk_pages(pages, settings.chunk_size, settings.chunk_overlap)
    print(f"Indexed {len(chunks)} chunks from {TEST_PDF_PATH}")

    results = []

    # Approach 1: Gemini embeddings
    results.append(evaluate_embedding_approach(
        "Gemini text-embedding-004",
        lambda texts: embed_batch(texts, settings.gemini_api_key, task_type="retrieval_document"),
        lambda q: embed_text(q, settings.gemini_api_key, task_type="retrieval_query"),
        chunks, test_set,
    ))

    # Approach 2: local sentence-transformers (optional, free/offline)
    try:
        from sentence_transformers import SentenceTransformer
        st_model = SentenceTransformer("all-MiniLM-L6-v2")

        results.append(evaluate_embedding_approach(
            "sentence-transformers (all-MiniLM-L6-v2)",
            lambda texts: st_model.encode(texts).tolist(),
            lambda q: st_model.encode([q])[0].tolist(),
            chunks, test_set,
        ))
    except ImportError:
        print("\n(sentence-transformers not installed — skipping local embedding comparison. "
              "Run `pip install sentence-transformers` to include it.)")

    with open(RESULTS_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"\nResults saved to {RESULTS_CSV}")


if __name__ == "__main__":
    main()