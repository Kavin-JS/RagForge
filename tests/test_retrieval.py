"""Unit tests for DocumentStore, DenseRetrieval, and SparseRetrieval."""

import pytest
import numpy as np
import json
import os
import sys
import tempfile

# Allow importing from src/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.document_store import DocumentStore
from src.dense_retrieval import DenseRetrieval
from src.sparse_retrieval import SparseRetrieval


# ─── fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_docs():
    return [
        "Python list comprehensions are a concise way to create lists.",
        "BM25 is a probabilistic ranking function for information retrieval.",
        "Transformers use self-attention to model long-range dependencies.",
        "Docker containers package applications and their dependencies.",
        "Gradient descent minimises the loss function iteratively.",
    ]


@pytest.fixture
def doc_store_from_json(sample_docs, tmp_path):
    path = tmp_path / "docs.json"
    records = [{"text": t, "source": "test", "category": "technical"} for t in sample_docs]
    path.write_text(json.dumps(records))
    store = DocumentStore()
    store.load_from_json(str(path))
    return store


@pytest.fixture
def dense(sample_docs):
    dr = DenseRetrieval()
    dr.build_index(sample_docs)
    return dr


@pytest.fixture
def sparse(sample_docs):
    sr = SparseRetrieval()
    sr.build_index(sample_docs)
    return sr


# ─── DocumentStore ───────────────────────────────────────────────────────────

class TestDocumentStore:
    def test_load_correct_count(self, doc_store_from_json, sample_docs):
        assert doc_store_from_json.size() == len(sample_docs)

    def test_get_document_returns_text_and_meta(self, doc_store_from_json, sample_docs):
        text, meta = doc_store_from_json.get_document(0)
        assert text == sample_docs[0]
        assert "source" in meta and "category" in meta

    def test_metadata_defaults_for_missing_fields(self, tmp_path):
        path = tmp_path / "minimal.json"
        path.write_text(json.dumps([{"text": "hello"}]))
        store = DocumentStore()
        store.load_from_json(str(path))
        _, meta = store.get_document(0)
        assert meta["source"] == ""
        assert meta["url"] == ""
        assert meta["category"] == ""

    def test_size_empty(self, tmp_path):
        path = tmp_path / "empty.json"
        path.write_text("[]")
        store = DocumentStore()
        store.load_from_json(str(path))
        assert store.size() == 0


# ─── DenseRetrieval ──────────────────────────────────────────────────────────

class TestDenseRetrieval:
    def test_retrieve_returns_k_results(self, dense):
        results = dense.retrieve("machine learning", k=3)
        assert len(results) == 3

    def test_retrieve_returns_tuples_of_int_float(self, dense):
        results = dense.retrieve("Python programming", k=2)
        for idx, score in results:
            assert isinstance(idx, int)
            assert isinstance(score, float)

    def test_similarity_scores_between_0_and_1(self, dense):
        results = dense.retrieve("deep learning", k=5)
        for _, score in results:
            assert 0.0 < score <= 1.0

    def test_results_sorted_descending(self, dense):
        results = dense.retrieve("containers docker", k=5)
        scores = [s for _, s in results]
        assert scores == sorted(scores, reverse=True)

    def test_top_result_is_semantically_relevant(self, dense, sample_docs):
        results = dense.retrieve("list comprehension Python", k=5)
        top_idx, _ = results[0]
        assert "Python" in sample_docs[top_idx] or "list" in sample_docs[top_idx].lower()


# ─── SparseRetrieval ─────────────────────────────────────────────────────────

class TestSparseRetrieval:
    def test_retrieve_returns_k_results(self, sparse):
        results = sparse.retrieve("Python list", k=3)
        assert len(results) == 3

    def test_retrieve_returns_tuples_of_int_float(self, sparse):
        results = sparse.retrieve("Docker container", k=2)
        for idx, score in results:
            assert isinstance(idx, int)
            assert isinstance(score, float)

    def test_exact_keyword_match_scores_high(self, sparse, sample_docs):
        results = sparse.retrieve("BM25 ranking retrieval", k=5)
        top_idx, top_score = results[0]
        assert "BM25" in sample_docs[top_idx]
        assert top_score > 0

    def test_results_sorted_descending(self, sparse):
        results = sparse.retrieve("gradient descent optimisation", k=5)
        scores = [s for _, s in results]
        assert scores == sorted(scores, reverse=True)

    def test_unrelated_query_still_returns_results(self, sparse):
        results = sparse.retrieve("zzz completely unrelated xyz", k=3)
        assert len(results) == 3  # BM25 always returns k results

    def test_empty_query_does_not_crash(self, sparse):
        results = sparse.retrieve("", k=3)
        assert len(results) == 3
