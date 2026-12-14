"""
CLI entry point and top-level `answer()` export for the Mirai Handbook RAG System.
"""

from __future__ import annotations

import json
import sys

from rag_engine import answer, get_corpus_stats, get_or_build_vector_store

ASSESSMENT_QUESTIONS = [
    "I have 72% attendance this semester. How many attendance marks will I receive, and am I eligible to appear for the final examination?",
    "Within how many days after recovery must a student submit supporting documents for Medical Leave? What happens if the documents are submitted after this period?",
    "What is the monthly subscription fee for using the campus swimming pool and indoor squash court?",
    "What minimum percentage of batch-student support is required to propose a new student club, and which authority reviews the proposal first?",
    "What is the default WPA2 password for the Mirai_Student_5G campus Wi-Fi network?",
]


def run_assessment() -> None:
    print("Initializing / loading persisted ChromaDB...")
    get_or_build_vector_store(rebuild=False)
    print(json.dumps(get_corpus_stats(), indent=2))
    print("\n" + "=" * 72)
    for idx, q in enumerate(ASSESSMENT_QUESTIONS, start=1):
        res = answer(q)
        print(f"\nQ{idx}: {q}")
        print(f"Answer: {res['answer']}")
        print(f"Sources: {res['sources']}")
        print("-" * 72)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
        print(json.dumps(answer(query), indent=2))
    else:
        run_assessment()
