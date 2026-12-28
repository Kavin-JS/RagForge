"""Unit tests for RAGCache, AdaptiveRetrieval, TokenCounter, and Evaluator."""

import json
import pytest
import time
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.cache import RAGCache
from src.adaptive import AdaptiveRetrieval
from src.config import CONFIG
from src.token_counter import TokenCounter
from src.evaluator import Evaluator


# ─── RAGCache ────────────────────────────────────────────────────────────────

class TestRAGCache:
    def test_miss_on_empty_cache(self):
        cache = RAGCache()
        assert cache.get("hello") is None

    def test_set_and_get_returns_response(self):
        cache = RAGCache()
        resp = {"answer": "42", "source": "direct_generation"}
        cache.set("test query", resp)
        assert cache.get("test query") == resp

    def test_case_insensitive_key(self):
        cache = RAGCache()
        resp = {"answer": "yes"}
        cache.set("Hello World", resp)
        # Same query in different case should hit
        assert cache.get("hello world") == resp

    def test_expired_entry_returns_none(self):
        cache = RAGCache(ttl_hours=0)  # immediately expired
        cache.set("query", {"answer": "x"})
        # Force expiry by manipulating the cache entry
        key = cache._hash_query("query")
        from datetime import datetime, timedelta, timezone
        cache.cache[key]["expires_at"] = datetime.now(timezone.utc) - timedelta(seconds=1)
        assert cache.get("query") is None

    def test_expired_entry_removed_from_cache(self):
        cache = RAGCache(ttl_hours=0)
        cache.set("query", {"answer": "x"})
        key = cache._hash_query("query")
        from datetime import datetime, timedelta, timezone
        cache.cache[key]["expires_at"] = datetime.now(timezone.utc) - timedelta(seconds=1)
        cache.get("query")
        assert key not in cache.cache

    def test_stats_track_hits_and_misses(self):
        cache = RAGCache()
        cache.set("q1", {"answer": "a"})
        cache.get("q1")   # hit
        cache.get("q2")   # miss
        cache.get("q2")   # miss
        stats = cache.get_stats()
        assert stats["hits"] == 1
        assert stats["misses"] == 2

    def test_hit_rate_percentage(self):
        cache = RAGCache()
        cache.set("q", {"answer": "x"})
        cache.get("q")   # hit
        cache.get("q")   # hit
        cache.get("z")   # miss
        stats = cache.get_stats()
        # 2 hits / 3 total = 66.7%
        assert abs(stats["hit_rate"] - 200 / 3) < 1.0

    def test_hit_rate_is_percentage_not_ratio(self):
        cache = RAGCache()
        cache.set("q", {"answer": "x"})
        cache.get("q")
        stats = cache.get_stats()
        assert stats["hit_rate"] > 1.0  # must be > 1 to confirm it's a %, not 0-1

    def test_clear_empties_cache(self):
        cache = RAGCache()
        cache.set("q", {"answer": "x"})
        cache.clear()
        assert cache.get("q") is None
        assert cache.get_stats()["cached_items"] == 0

    def test_cached_items_count(self):
        cache = RAGCache()
        cache.set("a", {"answer": "1"})
        cache.set("b", {"answer": "2"})
        assert cache.get_stats()["cached_items"] == 2


# ─── AdaptiveRetrieval ───────────────────────────────────────────────────────

class TestAdaptiveRetrieval:
    @pytest.fixture
    def adaptive(self):
        return AdaptiveRetrieval(api_key="dummy")

    def test_very_simple_query_low_complexity(self, adaptive):
        for query in ("hi", "Hello!", "What is 2 + 2?", "12 * (3 + 4) = ?", "what's 10/4"):
            assert adaptive.measure_complexity(query) < CONFIG["complexity_threshold"], query
        # Everything else is looked up, including all the evaluation questions.
        with open(CONFIG["test_queries_path"], encoding="utf-8") as f:
            questions = [q["query"] for q in json.load(f)]
        for query in ["Decorators", "What is 3NF?", "What is 802.11?", "2 + 2 in modular arithmetic?", *questions]:
            assert adaptive.measure_complexity(query) >= CONFIG["complexity_threshold"], query

    def test_question_mark_increases_complexity(self, adaptive):
        score = adaptive.measure_complexity("What is the capital of France?")
        assert score >= 0.3

    def test_long_query_increases_complexity(self, adaptive):
        query = " ".join(["word"] * 25)
        score = adaptive.measure_complexity(query)
        assert score > 0.0

    def test_acronym_increases_complexity(self, adaptive):
        score_with = adaptive.measure_complexity("Explain NLP techniques")
        score_without = adaptive.measure_complexity("Explain natural language processing techniques")
        assert score_with >= score_without

    def test_score_clamped_to_1(self, adaptive):
        # Very long query with all factors active
        query = "WHAT IS " + "word " * 30 + "??? 123"
        score = adaptive.measure_complexity(query)
        assert score <= 1.0

    def test_score_non_negative(self, adaptive):
        score = adaptive.measure_complexity("")
        assert score >= 0.0


# ─── TokenCounter ────────────────────────────────────────────────────────────

class TestTokenCounter:
    def test_initial_counts_zero(self):
        tc = TokenCounter()
        assert tc.total_input_tokens == 0
        assert tc.total_output_tokens == 0

    def test_add_usage_accumulates(self):
        tc = TokenCounter()
        tc.add_usage(100, 50)
        tc.add_usage(200, 100)
        assert tc.total_input_tokens == 300
        assert tc.total_output_tokens == 150


    def test_get_cost_uses_listed_rate(self, monkeypatch):
        monkeypatch.setattr("src.token_counter.RATES_PER_1M", {"paid": {"input": 3.0, "output": 15.0}})
        tc = TokenCounter(model="paid")
        tc.add_usage(1_000_000, 1_000_000)
        cost = tc.get_cost()
        assert cost == pytest.approx(18.0)

    def test_unlisted_model_costs_zero(self):
        tc = TokenCounter(model="unlisted")
        tc.add_usage(1000, 500)
        assert tc.get_cost() == 0.0

    def test_get_summary_keys(self):
        tc = TokenCounter()
        tc.add_usage(1000, 500)
        summary = tc.get_summary()
        assert "total_input_tokens" in summary
        assert "total_output_tokens" in summary
        assert "estimated_cost_usd" in summary
        assert "avg_cost_per_api_call" in summary

    def test_zero_usage_cost_is_zero(self):
        tc = TokenCounter()
        assert tc.get_cost() == 0.0


# ─── Evaluator ───────────────────────────────────────────────────────────────

class TestEvaluator:
    @pytest.fixture
    def ev(self):
        return Evaluator()

    def test_ndcg_perfect_ranking(self, ev):
        predicted = [0, 1, 2]
        relevant  = [0, 1]
        score = ev.compute_ndcg(predicted, relevant, k=5)
        assert score == pytest.approx(1.0)

    def test_ndcg_no_relevant(self, ev):
        assert ev.compute_ndcg([0, 1, 2], [], k=5) == 0.0

    def test_ndcg_no_overlap(self, ev):
        assert ev.compute_ndcg([0, 1], [2, 3], k=5) == 0.0

    def test_mrr_first_relevant_at_rank_1(self, ev):
        assert ev.compute_mrr([5, 1, 2], [5], k=5) == pytest.approx(1.0)

    def test_mrr_first_relevant_at_rank_2(self, ev):
        assert ev.compute_mrr([0, 5, 2], [5], k=5) == pytest.approx(0.5)

    def test_mrr_no_relevant(self, ev):
        assert ev.compute_mrr([0, 1, 2], [9], k=5) == 0.0

    def test_precision_at_k(self, ev):
        predicted = [0, 1, 2, 3, 4]
        relevant  = [0, 2]
        score = ev.compute_precision(predicted, relevant, k=5)
        assert score == pytest.approx(2 / 5)

    def test_recall_at_k(self, ev):
        predicted = [0, 1, 2]
        relevant  = [0, 2, 9]
        score = ev.compute_recall(predicted, relevant, k=3)
        assert score == pytest.approx(2 / 3)

    def test_map_at_k(self, ev):
        predicted = [0, 1, 2]
        relevant  = [0, 2]
        # P@1=1/1 when 0 found; P@3=2/3 when 2 found; MAP = (1/1 + 2/3) / 2
        score = ev.compute_map(predicted, relevant, k=3)
        expected = (1.0 + 2 / 3) / 2
        assert score == pytest.approx(expected)

    def test_keyword_accuracy_all_match(self, ev):
        score = ev.compute_answer_accuracy("The answer involves Python and lists", ["python", "lists"])
        assert score == pytest.approx(1.0)

    def test_keyword_accuracy_no_match(self, ev):
        score = ev.compute_answer_accuracy("Nothing relevant here", ["python", "lists"])
        assert score == pytest.approx(0.0)

    def test_keyword_accuracy_empty_keywords(self, ev):
        assert ev.compute_answer_accuracy("any answer", []) == 0.0

    def test_length_penalty_in_range(self, ev):
        answer = " ".join(["word"] * 200)  # exactly target
        assert ev.compute_answer_length_penalty(answer, target_length=200) == pytest.approx(1.0)

    def test_length_penalty_too_short(self, ev):
        answer = "short"
        assert ev.compute_answer_length_penalty(answer, target_length=200) == pytest.approx(0.5)

    def test_length_penalty_too_long(self, ev):
        answer = " ".join(["word"] * 500)
        assert ev.compute_answer_length_penalty(answer, target_length=200) == pytest.approx(0.7)

    def test_compute_latency_stats_keys(self, ev):
        latencies = [0.1, 0.5, 1.0, 2.0, 3.0]
        stats = ev.compute_latency_stats(latencies)
        assert all(k in stats for k in ["p50", "p95", "p99", "mean", "std"])

    def test_evaluator_results_not_populated(self, ev):
        """Spec note: self.results is never populated by evaluate_system()."""
        assert ev.results == []
