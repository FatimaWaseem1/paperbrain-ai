from pdf_assistant.prompts import build_chat_prompt, build_mcq_prompt, build_quiz_prompt


def test_chat_prompt_includes_source_and_question():
    chunks = [{"page": 3, "source": "notes.pdf", "text": "Overfitting is..."}]
    prompt = build_chat_prompt("What is overfitting?", chunks)
    assert "[Page 3 - notes.pdf]" in prompt
    assert "What is overfitting?" in prompt


def test_quiz_prompt_uses_requested_count():
    assert "generate 7 open-ended" in build_quiz_prompt("text", n=7)


def test_mcq_prompt_asks_for_json():
    assert "valid JSON" in build_mcq_prompt("text")
