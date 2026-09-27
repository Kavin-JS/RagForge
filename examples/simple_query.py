"""
Simple demonstration of AdvancedRAG vs BasicRAG.

Usage:
    export ANTHROPIC_API_KEY="your-key"
    python -m examples.simple_query
"""

import json
import os
import sys
import time

# Resolve project root
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.config import CONFIG
from src.rag import AdvancedRAG, BasicRAG


DEMO_QUERIES = [
    "How does Reciprocal Rank Fusion combine dense and sparse retrieval?",
    "What is the difference between a cross-encoder and a bi-encoder?",
    "What is 2 + 2?",  # low-complexity → direct generation (no retrieval)
]


def print_result(label: str, result: dict, elapsed: float) -> None:
    print(f"\n{'─'*60}")
    print(f"[{label}]  ({elapsed:.2f}s)")
    print(f"Source: {result.get('source')}")
    if result.get("used_retrieval"):
        print(f"Docs retrieved: {result.get('retrieved_docs')}  "
              f"IDs: {result.get('retrieved_doc_ids')}")
    if "complexity" in result:
        print(f"Complexity score: {result['complexity']:.3f}")
    print(f"\nAnswer:\n{result['answer']}")


def main() -> None:
    api_key = CONFIG.get("api_key", "")
    if not api_key:
        print("ERROR: ANTHROPIC_API_KEY not set.")
        sys.exit(1)

    print("Building AdvancedRAG index…")
    advanced = AdvancedRAG(CONFIG)

    print("Building BasicRAG index…")
    basic = BasicRAG(CONFIG)

    for query in DEMO_QUERIES:
        print(f"\n{'='*60}")
        print(f"QUERY: {query}")

        t0 = time.time()
        adv_result = advanced.query(query)
        adv_time = time.time() - t0
        print_result("AdvancedRAG", adv_result, adv_time)

        t0 = time.time()
        basic_result = basic.query(query)
        basic_time = time.time() - t0
        print_result("BasicRAG", basic_result, basic_time)

    print(f"\n{'='*60}")
    print("Cache stats:", json.dumps(advanced.cache.get_stats(), indent=2))


if __name__ == "__main__":
    main()
