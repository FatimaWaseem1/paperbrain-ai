"""
Runs the evaluation across multiple chunk_size / chunk_overlap combinations
and reports how retrieval hit-rate changes — this is the "experiment" that
turns your project from a demo into an evaluation-driven study.

Run:
    python eval/chunking_experiment.py
"""

import json
import os
import sys
import csv

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

import matplotlib.pyplot as plt
from pdf_assistant.rag_chain import RAGPipeline
from pdf_assistant.config import settings
from run_evaluation import score_retrieval, TEST_PDF_PATH, TEST_SET_PATH

CHUNK_SIZES = [300, 500, 800, 1200]
CHUNK_OVERLAPS = [0, 100, 200]

RESULTS_CSV = os.path.join(os.path.dirname(__file__), "chunking_experiment_results.csv")
RESULTS_PLOT = os.path.join(os.path.dirname(__file__), "chunking_experiment_plot.png")


def run_experiment():
    with open(TEST_SET_PATH, "r", encoding="utf-8") as f:
        test_set = json.load(f)

    results = []

    for chunk_size in CHUNK_SIZES:
        for overlap in CHUNK_OVERLAPS:
            if overlap >= chunk_size:
                continue  # nonsensical combination

            print(f"\n--- chunk_size={chunk_size}, overlap={overlap} ---")
            pipeline = RAGPipeline(api_key=settings.gemini_api_key,
                                    chunk_size=chunk_size, chunk_overlap=overlap)
            pipeline.add_pdf_from_path(TEST_PDF_PATH)

            hits = 0
            for item in test_set:
                retrieved = pipeline.retrieve_chunks(item["question"], k=settings.top_k)
                if score_retrieval(retrieved, item["expected_keywords"]):
                    hits += 1

            hit_rate = hits / len(test_set)
            print(f"    hit_rate={hit_rate:.1%}  (chunks indexed: {len(pipeline.vector_store.chunks)})")

            results.append({
                "chunk_size": chunk_size,
                "chunk_overlap": overlap,
                "hit_rate": hit_rate,
                "num_chunks": len(pipeline.vector_store.chunks),
            })

    return results


def save_results(results):
    with open(RESULTS_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"\nResults saved to {RESULTS_CSV}")


def plot_results(results):
    fig, ax = plt.subplots(figsize=(8, 5))
    for overlap in CHUNK_OVERLAPS:
        subset = [r for r in results if r["chunk_overlap"] == overlap]
        if not subset:
            continue
        sizes = [r["chunk_size"] for r in subset]
        hit_rates = [r["hit_rate"] * 100 for r in subset]
        ax.plot(sizes, hit_rates, marker="o", label=f"overlap={overlap}")

    ax.set_xlabel("Chunk Size")
    ax.set_ylabel("Retrieval Hit-Rate (%)")
    ax.set_title("Retrieval Hit-Rate vs. Chunk Size / Overlap")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS_PLOT, dpi=150)
    print(f"Plot saved to {RESULTS_PLOT}")


if __name__ == "__main__":
    results = run_experiment()
    save_results(results)
    plot_results(results)