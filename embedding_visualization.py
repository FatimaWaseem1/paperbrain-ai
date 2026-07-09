"""
Visualizes chunk embeddings in 2D using PCA, colored by source page —
demonstrates understanding of what embeddings represent and basic
dimensionality reduction, both genuinely DS-relevant skills.

Run:
    python eval/embedding_visualization.py
"""

import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

from pdf_assistant.pdf_processor import extract_text_from_pdf
from pdf_assistant.chunking import chunk_pages
from pdf_assistant.gemini_client import embed_batch
from pdf_assistant.config import settings
from run_evaluation import TEST_PDF_PATH

OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "embedding_plot.png")


def main():
    pages = extract_text_from_pdf(TEST_PDF_PATH)
    chunks = chunk_pages(pages, settings.chunk_size, settings.chunk_overlap)
    print(f"Embedding {len(chunks)} chunks for visualization...")

    texts = [c["text"] for c in chunks]
    embeddings = embed_batch(texts, settings.gemini_api_key, task_type="retrieval_document")
    vectors = np.array(embeddings)

    pca = PCA(n_components=2)
    reduced = pca.fit_transform(vectors)

    pages_numbers = [c["page"] for c in chunks]

    fig, ax = plt.subplots(figsize=(9, 7))
    scatter = ax.scatter(reduced[:, 0], reduced[:, 1], c=pages_numbers, cmap="viridis", s=60, alpha=0.8)
    ax.set_xlabel("PCA Component 1")
    ax.set_ylabel("PCA Component 2")
    ax.set_title("Chunk Embeddings (PCA), colored by source page")
    cbar = fig.colorbar(scatter, ax=ax)
    cbar.set_label("Page Number")
    fig.tight_layout()
    fig.savefig(OUTPUT_PATH, dpi=150)
    print(f"Plot saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()