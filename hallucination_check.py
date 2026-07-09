"""
Checks whether generated answers stay grounded in the retrieved context,
or introduce facts not present in it — a real, actively-discussed RAG
evaluation problem (faithfulness/groundedness).

Run:
    python eval/hallucination_check.py
"""

import json
import os
import sys
import csv

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

import google.generativeai as genai
from pdf_assistant.rag_chain import RAGPipeline
from pdf_assistant.config import settings
from run_evaluation import TEST_PDF_PATH, TEST_SET_PATH

RESULTS_CSV = os.path.join(os.path.dirname(__file__), "hallucination_check_results.csv")

GROUNDING_JUDGE_PROMPT = """You are checking whether an AI-generated answer is fully
supported by the given context, or whether it introduces information NOT present
in the context (a hallucination).

Context:
{context}

AI-Generated Answer:
{answer}

Respond with ONLY one word:
- "grounded" if every claim in the answer is supported by the context
- "hallucinated" if the answer includes facts, numbers, or claims not present in the context
"""


def main():
    if not settings.gemini_api_key:
        raise EnvironmentError("Set GEMINI_API_KEY before running this script.")

    with open(TEST_SET_PATH, "r", encoding="utf-8") as f:
        test_set = json.load(f)

    pipeline = RAGPipeline(api_key=settings.gemini_api_key)
    pipeline.add_pdf_from_path(TEST_PDF_PATH)

    genai.configure(api_key=settings.gemini_api_key)
    judge_model = genai.GenerativeModel("gemini-2.0-flash")

    results = []
    grounded_count = 0

    for item in test_set:
        question = item["question"]
        retrieved_chunks = pipeline.retrieve_chunks(question, k=settings.top_k)
        context = "\n\n".join(retrieved_chunks)
        answer = pipeline.generate_answer(question, retrieved_chunks)

        judge_prompt = GROUNDING_JUDGE_PROMPT.format(context=context, answer=answer)
        try:
            verdict = judge_model.generate_content(judge_prompt).text.strip().lower()
            verdict = "grounded" if "grounded" in verdict and "hallucinated" not in verdict else "hallucinated"
        except Exception as e:
            verdict = f"error: {e}"

        if verdict == "grounded":
            grounded_count += 1

        print(f"[{item['id']}] {question[:50]}... -> {verdict}")

        results.append({
            "id": item["id"],
            "question": question,
            "answer": answer,
            "grounding_verdict": verdict,
        })

    grounding_rate = grounded_count / len(test_set)
    print(f"\nGrounding Rate: {grounding_rate:.1%} ({grounded_count}/{len(test_set)})")

    with open(RESULTS_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"Results saved to {RESULTS_CSV}")


if __name__ == "__main__":
    main()