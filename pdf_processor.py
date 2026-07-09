"""
PDF text extraction using PyMuPDF (fitz).

Keeps page numbers attached to each block of extracted text, so retrieved
chunks can later be traced back to "this came from page 4 of document.pdf" —
important for both UX (citations) and for multi-PDF source attribution.
"""

from typing import List, Dict
import fitz  # PyMuPDF


def extract_text_from_pdf(file_path: str, source_name: str = None) -> List[Dict]:
    """
    Extract text page-by-page from a PDF file.

    Returns a list of dicts:
        [{"page": 1, "text": "...", "source": "document.pdf"}, ...]
    """
    source_name = source_name or file_path.split("/")[-1].split("\\")[-1]

    pages_data = []
    doc = fitz.open(file_path)
    for page_num, page in enumerate(doc, start=1):
        text = page.get_text().strip()
        if text:  # skip fully blank pages (common at start/end of PDFs)
            pages_data.append({
                "page": page_num,
                "text": text,
                "source": source_name,
            })
    doc.close()
    return pages_data


def extract_text_from_bytes(file_bytes: bytes, source_name: str) -> List[Dict]:
    """Same as above, but works directly from in-memory bytes — useful for
    Streamlit's `st.file_uploader`, which gives you bytes rather than a path."""
    pages_data = []
    doc = fitz.open(stream=file_bytes, filetype="pdf")
    for page_num, page in enumerate(doc, start=1):
        text = page.get_text().strip()
        if text:
            pages_data.append({
                "page": page_num,
                "text": text,
                "source": source_name,
            })
    doc.close()
    return pages_data