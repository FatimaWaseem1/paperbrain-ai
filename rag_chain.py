"""
Ties the full RAG pipeline together: PDF -> chunks -> vector store -> retrieval
-> generation. This is the single module the Streamlit app AND the eval
scripts both import from, so there's exactly one source of truth for how
retrieval and generation work.
"""

from typing import List, Dict, Optional

from .config import settings
from .pdf_processor import extract_text_from_pdf, extract_text_from_bytes
from .chunking import chunk_pages
from .vector_store import PDFVectorStore
from .gemini_client import generate_content, GeminiChatSession
from .prompts import (
    CHAT_SYSTEM_INSTRUCTION,
    build_chat_prompt,
    build_summary_prompt,
    build_quiz_prompt,
    build_mcq_prompt,
    build_explain_prompt,
)


class RAGPipeline:
    """
    Holds one vector store (potentially built from multiple PDFs) and exposes
    the operations needed by both the UI and the evaluation harness.
    """

    def __init__(self, api_key: str = None, chunk_size: int = None, chunk_overlap: int = None):
        self.api_key = api_key or settings.gemini_api_key
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap
        self.vector_store = PDFVectorStore(self.api_key, settings.embedding_model)

    # -- Ingestion -----------------------------------------------------
    def add_pdf_from_path(self, file_path: str, source_name: str = None):
        pages = extract_text_from_pdf(file_path, source_name)
        chunks = chunk_pages(pages, self.chunk_size, self.chunk_overlap)
        self.vector_store.add(chunks)

    def add_pdf_from_bytes(self, file_bytes: bytes, source_name: str):
        pages = extract_text_from_bytes(file_bytes, source_name)
        chunks = chunk_pages(pages, self.chunk_size, self.chunk_overlap)
        self.vector_store.add(chunks)

    # -- Retrieval (used directly by eval/run_evaluation.py) ------------
    def retrieve_chunks(self, question: str, k: int = None) -> List[str]:
        """Returns retrieved chunk TEXT ONLY — matches the interface expected
        by eval/run_evaluation.py's retrieve_chunks() hook."""
        k = k or settings.top_k
        results = self.vector_store.search(question, k=k)
        return [r["text"] for r in results]

    def retrieve_chunks_with_metadata(self, question: str, k: int = None) -> List[Dict]:
        """Same as above but keeps page/source metadata, for citations in the UI."""
        k = k or settings.top_k
        return self.vector_store.search(question, k=k)

    # -- Generation (used directly by eval/run_evaluation.py) -----------
    def generate_answer(self, question: str, retrieved_chunks) -> str:
        """
        Matches the interface expected by eval/run_evaluation.py's
        generate_answer() hook. Accepts either plain text chunks or
        dicts-with-metadata (handles both for convenience).
        """
        if retrieved_chunks and isinstance(retrieved_chunks[0], str):
            retrieved_chunks = [{"text": t, "page": "?", "source": "?"} for t in retrieved_chunks]

        prompt = build_chat_prompt(question, retrieved_chunks)
        return generate_content(
            prompt, self.api_key, settings.chat_model,
            temperature=settings.temperature, max_output_tokens=settings.max_output_tokens,
        )

    def start_chat_session(self) -> GeminiChatSession:
        """For the Streamlit chat tab — multi-turn, remembers prior Q&A in the session."""
        return GeminiChatSession(self.api_key, settings.chat_model, CHAT_SYSTEM_INSTRUCTION)

    # -- Feature: Summarization ------------------------------------------
    def summarize(self, style: str = "bullet points", length: str = "medium",
                  section_query: Optional[str] = None) -> str:
        if section_query:
            chunks = self.vector_store.search(section_query, k=8)
            text = "\n\n".join(c["text"] for c in chunks)
        else:
            text = self.vector_store.get_all_text()

        prompt = build_summary_prompt(text, style, length)
        return generate_content(
            prompt, self.api_key, settings.chat_model,
            temperature=0.2, max_output_tokens=settings.max_output_tokens,
        )

    # -- Feature: Quiz generation ------------------------------------------
    def generate_quiz(self, n: int = 5, difficulty: str = "medium") -> str:
        text = self.vector_store.get_all_text()
        prompt = build_quiz_prompt(text, n, difficulty)
        return generate_content(
            prompt, self.api_key, settings.chat_model,
            temperature=0.5, max_output_tokens=settings.max_output_tokens,
        )

    # -- Feature: MCQ generation --------------------------------------------
    def generate_mcqs(self, n: int = 5) -> str:
        text = self.vector_store.get_all_text()
        prompt = build_mcq_prompt(text, n)
        return generate_content(
            prompt, self.api_key, settings.chat_model,
            temperature=0.5, max_output_tokens=settings.max_output_tokens,
        )

    # -- Feature: Explain difficult topics -----------------------------------
    def explain(self, topic: Optional[str] = None) -> str:
        if topic:
            chunks = self.vector_store.search(topic, k=6)
            text = "\n\n".join(c["text"] for c in chunks)
        else:
            text = self.vector_store.get_all_text()

        prompt = build_explain_prompt(text, topic)
        return generate_content(
            prompt, self.api_key, settings.chat_model,
            temperature=0.3, max_output_tokens=settings.max_output_tokens,
        )