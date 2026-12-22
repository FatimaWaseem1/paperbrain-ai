"""
Centralized configuration for the AI PDF Chat Assistant.

All tunable pipeline parameters (chunk size, top_k, models, etc.) live here
so experiments (eval/chunking_experiment.py etc.) can override them without
touching the core pipeline code.
"""

import os
from dataclasses import dataclass

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


@dataclass
class Settings:
    app_title: str = "AI PDF Chat Assistant"
    app_icon: str = "📄"

    gemini_api_key: str = os.environ.get("GEMINI_API_KEY", "")

    chat_model: str = os.environ.get("CHAT_MODEL", "gemini-3.6-flash")
    embedding_model: str = os.environ.get("EMBEDDING_MODEL", "models/gemini-embedding-001")

    chunk_size: int = int(os.environ.get("CHUNK_SIZE", 800))
    chunk_overlap: int = int(os.environ.get("CHUNK_OVERLAP", 150))
    top_k: int = int(os.environ.get("TOP_K", 4))
    temperature: float = float(os.environ.get("TEMPERATURE", 0.3))
    max_output_tokens: int = int(os.environ.get("MAX_OUTPUT_TOKENS", 1024))


settings = Settings()