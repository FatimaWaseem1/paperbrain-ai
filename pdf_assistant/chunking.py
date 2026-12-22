"""
Text chunking & preprocessing.

Uses LangChain's RecursiveCharacterTextSplitter, which tries to split on
paragraph boundaries first, then sentences, then words — preserving
semantic coherence better than a naive fixed-length character split.
"""

from typing import List, Dict
from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_pages(
    pages_data: List[Dict],
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> List[Dict]:
    """
    Split extracted page text into overlapping chunks.

    Input:  [{"page": 1, "text": "...", "source": "doc.pdf"}, ...]
    Output: [{"text": "...", "page": 1, "source": "doc.pdf", "chunk_id": 0}, ...]
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = []
    chunk_id = 0
    for page in pages_data:
        page_chunks = splitter.split_text(page["text"])
        for chunk_text in page_chunks:
            chunks.append({
                "text": chunk_text,
                "page": page["page"],
                "source": page["source"],
                "chunk_id": chunk_id,
            })
            chunk_id += 1

    return chunks


def preprocess_text(text: str) -> str:
    """Basic cleanup: collapse excessive whitespace/line breaks."""
    lines = [line.strip() for line in text.splitlines()]
    lines = [line for line in lines if line]
    return "\n".join(lines)