"""
Basic unit tests for the Data Science Q&A Chatbot.

Run with:
    pytest tests/

Note: these tests avoid calling the real Gemini API (no network access
required) by only testing pure-logic helpers and history conversion.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pdf_assistant.gemini_client import GeminiChatSession
from pdf_assistant.prompts import build_welcome_message, SYSTEM_INSTRUCTION
from pdf_assistant.config import settings


def test_welcome_message_not_empty():
    msg = build_welcome_message()
    assert isinstance(msg, str)
    assert len(msg) > 0


def test_system_instruction_mentions_data_science():
    assert "data science" in SYSTEM_INSTRUCTION.lower()


def test_history_conversion_roles():
    chat_history = [
        {"role": "user", "content": "What is overfitting?"},
        {"role": "assistant", "content": "Overfitting is..."},
    ]
    gemini_history = GeminiChatSession.to_gemini_history(chat_history)

    assert gemini_history[0]["role"] == "user"
    assert gemini_history[1]["role"] == "model"
    assert gemini_history[0]["parts"] == ["What is overfitting?"]


def test_default_settings_have_a_model():
    assert settings.default_model in settings.available_models


def test_gemini_session_requires_api_key():
    try:
        GeminiChatSession(api_key="", model_name="gemini-2.0-flash")
        assert False, "Expected ValueError for missing API key"
    except ValueError:
        pass