"""Central configuration — every key is consumed by the pipeline."""

import os
from pathlib import Path
from typing import Dict

from .llm import DEFAULT_MODEL

_DATA_DIR = Path(__file__).parent.parent / "data"


def get_config() -> Dict:
    """Return a fresh copy — mutations never affect other callers."""
    return {
        "api_key": os.getenv("LLM_API_KEY", ""),

        # Paths — absolute; override via env vars
        "documents_path":    os.getenv("RAG_DOCUMENTS_PATH",    str(_DATA_DIR / "documents.json")),
        "test_queries_path": os.getenv("RAG_TEST_QUERIES_PATH", str(_DATA_DIR / "test_queries.json")),

        # Models
        "embedding_model": "all-MiniLM-L6-v2",
        "reranker_model":  "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "llm_model":       DEFAULT_MODEL,

        # Retrieval
        "dense_k":              20,
        "sparse_k":             20,
        "candidate_k":          40,   # fused candidates passed to reranker
        "rerank_k":             5,
        "rrf_k":                60,
        "complexity_threshold": 0.01,  # only sums and greetings (score 0) skip retrieval
        "adaptive_max_tokens":  10,
        "reranker_batch_size":  32,

        # Summarisation
        "max_context_tokens":          8000,
        "summarize_chunk_size":        1000,
        "summarize_levels":            2,
        "summarize_chunk_max_tokens":  200,
        "summarize_doc_max_tokens":    300,
        "summarize_group_max_tokens":  400,
        "summarize_final_max_tokens":  500,

        # Cache
        "cache_ttl_hours": 24,
        "cache_max_size":  1000,   # max entries; oldest evicted when full

        # LLM generation
        "direct_gen_max_tokens":  500,
        "context_gen_max_tokens": 1000,

        # Evaluation
        "eval_k":            5,
        "eval_log_interval": 50,
    }


CONFIG = get_config()
