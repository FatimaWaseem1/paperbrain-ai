"""
eval/run_evaluation.py

Evaluation harness for the RAG PDF Chat Assistant — now wired directly into
the real pipeline (src/pdf_assistant/rag_chain.py), no more stubs.

IMPORTANT: Before running this, you must have already processed a PDF once
so there's something to retrieve from. This script builds its own pipeline
instance and processes a PDF you point it to via TEST_PDF_PATH below.

Run:
    python eval/run_evaluation.py
"""

import json
import os
import csv
import sys
from datetime import datetime

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

import google.generativeai as genai
from pdf_assistant.rag_chain import RAGPipeline
from pdf_assistant.config import settings

# ---------------------------------------------------------------------------
# CONFIG — point this at your actual test PDF
# ---------------------------------------------------------------------------
TEST_PDF_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "sample_ds_document.pdf")
TOP_K = settings.top_k
JUDGE_MODEL = "gemini-2.0-flash"

TEST_SET_PATH = os.path.join(os.path.dirname(__file__), "test_questions.json")
REPORT_MD_PATH = os.path.join(os.path.dirname(__file__), "evaluation_report.md")
REPORT_CSV_PATH = os.path.join(os.path.dirname(__file__), "evaluation_results.csv")


def score_retrieval(retrieved_chunks: list, expected_keywords: list) -> bool:
    combined_text = " ".join(retrieved_chunks).lower()
    return any(keyword.lower() in combined_text for keyword in expected_keywords)


JUDGE_PROMPT_TEMPLATE = """You are grading an AI-generated answer against a ground-truth answer.

Question: {question}
Ground Truth Answer: {ground_truth}
AI-Generated Answer: {generated_answer}

Score the AI-generated answer as exactly one of: "correct", "partial", or "wrong".
- "correct": captures the same key facts/meaning as the ground truth, even if worded differently.
- "partial": captures some but not all key facts, or is vague/incomplete.
- "wrong": missing the key point, factually incorrect, or off-topic.

Respond with ONLY the single word: correct, partial, or wrong.
"""


def score_answer_with_judge(judge_model, question, ground_truth, generated_answer) -> str:
    prompt = JUDGE_PROMPT_TEMPLATE.format(
        question=question, ground_truth=ground_truth, generated_answer=generated_answer
    )
    try:
        response = judge_model.generate_content(prompt)
        verdict = response.text.strip().lower()
        for option in ("correct", "partial", "wrong"):
            if option in verdict:
                return option
        return "wrong"
    except Exception as e:
        print(f"  [judge error] {e}")
        return "wrong"


def run_evaluation():
    if not settings.gemini_api_key:
        raise EnvironmentError("Set GEMINI_API_KEY in your environment before running evaluation.")

    with open(TEST_SET_PATH, "r", encoding="utf-8") as f:
        test_set = json.load(f)

    print(f"Building pipeline and processing test PDF: {TEST_PDF_PATH}")
    pipeline = RAGPipeline(api_key=settings.gemini_api_key)
    pipeline.add_pdf_from_path(TEST_PDF_PATH)
    print(f"Indexed {len(pipeline.vector_store.chunks)} chunks.\n")

    genai.configure(api_key=settings.gemini_api_key)
    judge_model = genai.GenerativeModel(JUDGE_MODEL)

    results = []
    print(f"Running evaluation on {len(test_set)} questions...\n")

    for item in test_set:
        qid, question, category = item["id"], item["question"], item["category"]
        ground_truth, expected_keywords = item["ground_truth"], item["expected_keywords"]

        print(f"[{qid}] ({category}) {question}")

        retrieved_chunks = pipeline.retrieve_chunks(question, k=TOP_K)
        retrieval_hit = score_retrieval(retrieved_chunks, expected_keywords)
        generated_answer = pipeline.generate_answer(question, retrieved_chunks)
        answer_verdict = score_answer_with_judge(judge_model, question, ground_truth, generated_answer)

        print(f"    retrieval_hit={retrieval_hit}  answer_verdict={answer_verdict}")

        results.append({
            "id": qid, "category": category, "question": question,
            "ground_truth": ground_truth, "generated_answer": generated_answer,
            "retrieval_hit": retrieval_hit, "answer_verdict": answer_verdict,
        })

    return results


def compute_summary(results):
    total = len(results)
    if total == 0:
        return None
    retrieval_hits = sum(1 for r in results if r["retrieval_hit"])
    correct = sum(1 for r in results if r["answer_verdict"] == "correct")
    partial = sum(1 for r in results if r["answer_verdict"] == "partial")
    wrong = sum(1 for r in results if r["answer_verdict"] == "wrong")

    categories = {}
    for r in results:
        cat = r["category"]
        categories.setdefault(cat, {"total": 0, "retrieval_hits": 0, "correct": 0, "partial": 0, "wrong": 0})
        categories[cat]["total"] += 1
        categories[cat]["retrieval_hits"] += int(r["retrieval_hit"])
        categories[cat][r["answer_verdict"]] += 1

    return {
        "total": total,
        "retrieval_hit_rate": retrieval_hits / total,
        "answer_accuracy": (correct + 0.5 * partial) / total,
        "correct": correct, "partial": partial, "wrong": wrong,
        "categories": categories,
    }


def write_csv(results):
    with open(REPORT_CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"\nRaw results saved to {REPORT_CSV_PATH}")


def write_markdown_report(results, summary):
    lines = [f"# RAG Evaluation Report", f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n"]

    if summary is None:
        lines.append("No questions were scored.")
    else:
        lines.append("## Overall Results")
        lines.append(f"- **Questions evaluated:** {summary['total']}")
        lines.append(f"- **Retrieval Hit-Rate:** {summary['retrieval_hit_rate']:.1%}")
        lines.append(f"- **Answer Accuracy:** {summary['answer_accuracy']:.1%} "
                      f"(correct={summary['correct']}, partial={summary['partial']}, wrong={summary['wrong']})\n")

        lines.append("## Per-Category Breakdown")
        lines.append("| Category | Questions | Retrieval Hit-Rate | Correct | Partial | Wrong |")
        lines.append("|---|---|---|---|---|---|")
        for cat, stats in summary["categories"].items():
            hit_rate = stats["retrieval_hits"] / stats["total"]
            lines.append(f"| {cat} | {stats['total']} | {hit_rate:.0%} | "
                          f"{stats['correct']} | {stats['partial']} | {stats['wrong']} |")

        lines.append("\n## Per-Question Detail")
        for r in results:
            lines.append(f"### [{r['id']}] {r['question']}")
            lines.append(f"- **Category:** {r['category']}")
            lines.append(f"- **Retrieval hit:** {r['retrieval_hit']}")
            lines.append(f"- **Ground truth:** {r['ground_truth']}")
            lines.append(f"- **Generated answer:** {r['generated_answer']}")
            lines.append(f"- **Verdict:** {r['answer_verdict']}\n")

    with open(REPORT_MD_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Markdown report saved to {REPORT_MD_PATH}")


if __name__ == "__main__":
    results = run_evaluation()
    summary = compute_summary(results)

    if summary:
        print("\n" + "=" * 50)
        print("SUMMARY")
        print("=" * 50)
        print(f"Retrieval Hit-Rate: {summary['retrieval_hit_rate']:.1%}")
        print(f"Answer Accuracy:    {summary['answer_accuracy']:.1%}")
        print(f"Correct={summary['correct']}  Partial={summary['partial']}  Wrong={summary['wrong']}")

    write_csv(results)
    write_markdown_report(results, summary)