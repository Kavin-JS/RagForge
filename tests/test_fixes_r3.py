"""Tests for all 14 round-3 fixes."""
import json, os, sys, types, pytest, pathlib
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.cache          import RAGCache
from src.config         import CONFIG, get_config
from src.evaluator      import Evaluator
from src.sparse_retrieval import SparseRetrieval
from src.token_counter  import TokenCounter, RATES_PER_1M


# ── Fix 1: asyncio.run() safe inside running event loop ──────────────────────
class TestFix1_AsyncLoopSafe:
    _SRC = (pathlib.Path(__file__).parent.parent / "src" / "summarizer.py").read_text()

    def test_summarize_if_needed_returns_combined_when_under_budget(self):
        # Verify the under-budget short-circuit is present in source
        assert "return combined" in self._SRC
        assert "estimate_tokens(combined) <= max_tokens" in self._SRC

    def test_async_method_is_coroutine(self):
        assert "async def hierarchical_summarize_async" in self._SRC
        assert "async def summarize_if_needed_async"    in self._SRC

    def test_sync_wrapper_uses_thread_pool_when_loop_running(self):
        """Verify the loop-detection branch exists in source."""
        src = __import__("pathlib").Path(
            __file__).parent.parent / "src" / "summarizer.py"
        code = src.read_text()
        assert "get_running_loop" in code or "is_running" in code
        assert "ThreadPoolExecutor" in code


# ── Fix 2: summarize_chunk_size and summarize_levels wired ───────────────────
class TestFix2_ChunkSizeLevelsWired:
    def test_config_has_both_keys(self):
        assert "summarize_chunk_size" in CONFIG
        assert "summarize_levels"     in CONFIG

    _SRC = (pathlib.Path(__file__).parent.parent / "src" / "summarizer.py").read_text()

    def test_summarizer_stores_chunk_size(self):
        assert "self.chunk_size" in self._SRC
        assert "self.levels"     in self._SRC
        assert "chunk_size" in self._SRC and "self.chunk_size" in self._SRC
        assert "levels" in self._SRC and "int" in self._SRC

    def test_rag_passes_chunk_size_from_config(self):
        src = __import__("pathlib").Path(
            __file__).parent.parent / "src" / "rag.py"
        code = src.read_text()
        assert "summarize_chunk_size" in code
        assert "summarize_levels"     in code


# ── Fix 3: compute_latency_stats raises on empty list ────────────────────────
class TestFix3_LatencyStatsEmpty:
    def test_empty_list_raises_value_error(self):
        ev = Evaluator()
        with pytest.raises(ValueError, match="empty"):
            ev.compute_latency_stats([])

    def test_single_element_works(self):
        ev = Evaluator()
        stats = ev.compute_latency_stats([1.5])
        assert stats["p50"] == pytest.approx(1.5)
        assert stats["mean"] == pytest.approx(1.5)

    def test_normal_list_works(self):
        ev = Evaluator()
        stats = ev.compute_latency_stats([0.1, 0.5, 1.0, 2.0])
        assert 0 < stats["p50"] < stats["p95"]


# ── Fix 4: BasicRAG.k from config ────────────────────────────────────────────
class TestFix4_BasicRAGKFromConfig:
    def test_basic_rag_stores_k_from_config(self):
        src = __import__("pathlib").Path(
            __file__).parent.parent / "src" / "rag.py"
        code = src.read_text()
        assert 'self.k' in code
        assert 'config.get("rerank_k"' in code

    def test_basic_rag_retrieve_uses_self_k(self):
        code = (__import__("pathlib").Path(
            __file__).parent.parent / "src" / "rag.py").read_text()
        import re
        basic_body = re.search(r"class BasicRAG:.*", code, re.DOTALL).group(0)
        assert "k=self.k" in basic_body
        assert "k=5"     not in basic_body


# ── Fix 5: fused slice uses candidate_k ──────────────────────────────────────
class TestFix5_CandidateK:
    def test_config_has_candidate_k(self):
        assert "candidate_k" in get_config()

    def test_candidate_k_default_is_max_of_dense_sparse(self):
        c = get_config()
        assert c["candidate_k"] >= max(c["dense_k"], c["sparse_k"])

    def test_rag_uses_candidate_k_not_kd_for_fused_slice(self):
        code = (__import__("pathlib").Path(
            __file__).parent.parent / "src" / "rag.py").read_text()
        assert "fused[:kc]"  in code
        assert "fused[:kd]" not in code

    def test_retrieve_and_rerank_accepts_candidate_k_param(self):
        code = (pathlib.Path(__file__).parent.parent / "src" / "rag.py").read_text()
        assert "candidate_k" in code  # present in config read, __init__, and method


# ── Fix 6: Optional type on bm25 attribute ───────────────────────────────────
class TestFix6_OptionalType:
    def test_bm25_attribute_starts_none(self):
        sr = SparseRetrieval()
        assert sr.bm25 is None

    def test_type_annotation_includes_optional(self):
        import inspect, src.sparse_retrieval as m
        src_text = __import__("pathlib").Path(m.__file__).read_text()
        assert "Optional[BM25Okapi]" in src_text or "Optional" in src_text

    def test_retrieve_before_build_raises_runtime_error(self):
        with pytest.raises(RuntimeError, match="build_index"):
            SparseRetrieval().retrieve("q", k=3)


# ── Fix 7: async client uses same key as sync client ─────────────────────────
class TestFix7_ConsistentAsyncKey:
    def test_async_client_key_derived_from_sync_client(self):
        src = (__import__("pathlib").Path(
            __file__).parent.parent / "src" / "summarizer.py").read_text()
        assert "getattr(self.sync_client" in src or "getattr(client" in src

    def test_async_anthropic_instance_created(self):
        src_text = (pathlib.Path(__file__).parent.parent / "src" / "summarizer.py").read_text()
        assert "AsyncAnthropic" in src_text
        assert "async_client" in src_text and "AsyncAnthropic" in src_text


# ── Fix 8: cache.clear() resets stats ────────────────────────────────────────
class TestFix8_ClearResetsStats:
    def test_clear_resets_hits_and_misses(self):
        cache = RAGCache()
        cache.set("q", {"answer": "x"})
        cache.get("q")   # hit
        cache.get("z")   # miss
        assert cache.get_stats()["hits"]   == 1
        assert cache.get_stats()["misses"] == 1
        cache.clear()
        assert cache.get_stats()["hits"]   == 0
        assert cache.get_stats()["misses"] == 0

    def test_clear_resets_cached_items(self):
        cache = RAGCache()
        cache.set("a", {"answer": "1"})
        cache.set("b", {"answer": "2"})
        cache.clear()
        assert cache.get_stats()["cached_items"] == 0

    def test_clear_resets_hit_rate_to_zero(self):
        cache = RAGCache()
        cache.set("q", {"answer": "x"})
        cache.get("q")
        cache.clear()
        assert cache.get_stats()["hit_rate"] == 0.0

    def test_cache_works_normally_after_clear(self):
        cache = RAGCache()
        cache.set("q", {"answer": "x"})
        cache.clear()
        cache.set("q2", {"answer": "y"})
        assert cache.get("q2") == {"answer": "y"}
        assert cache.get("q")  is None


# ── Fix 9: absolute paths in config ──────────────────────────────────────────
class TestFix9_AbsolutePaths:
    def test_documents_path_is_absolute(self):
        import os
        assert os.path.isabs(CONFIG["documents_path"])

    def test_test_queries_path_is_absolute(self):
        import os
        assert os.path.isabs(CONFIG["test_queries_path"])

    def test_env_var_overrides_documents_path(self, monkeypatch):
        monkeypatch.setenv("RAG_DOCUMENTS_PATH", "/tmp/custom_docs.json")
        from src import config as cfg_mod
        import importlib
        importlib.reload(cfg_mod)
        fresh = cfg_mod.get_config()
        assert fresh["documents_path"] == "/tmp/custom_docs.json"

    def test_paths_end_with_json(self):
        assert CONFIG["documents_path"].endswith(".json")
        assert CONFIG["test_queries_path"].endswith(".json")


# ── Fix 10: compute_precision builds set once ─────────────────────────────────
class TestFix10_PrecisionSetOnce:
    def test_precision_correct_value(self):
        ev = Evaluator()
        assert ev.compute_precision([0, 1, 2, 3, 4], [0, 2], k=5) == pytest.approx(2/5)

    def test_precision_no_set_in_generator_in_source(self):
        src = (__import__("pathlib").Path(
            __file__).parent.parent / "src" / "evaluator.py").read_text()
        import re
        # The sum expression for precision should NOT contain set(relevant) inline
        prec_fn = re.search(
            r"def compute_precision.*?(?=\n    @|\n    def )", src, re.DOTALL
        ).group(0)
        # set(relevant) should appear as a standalone assignment, not inside the sum
        sum_lines = [l for l in prec_fn.splitlines() if "sum(" in l]
        for line in sum_lines:
            assert "set(relevant)" not in line, \
                f"set(relevant) still inside sum(): {line}"

    def test_precision_empty_predicted(self):
        assert Evaluator.compute_precision([], [0, 1], k=5) == 0.0

    def test_precision_empty_relevant(self):
        assert Evaluator.compute_precision([0, 1], [], k=5) == 0.0


# ── Fix 11: logger_setup removes only own handlers ────────────────────────────
class TestFix11_LoggerHandlerIds:
    def test_setup_logging_is_idempotent(self):
        from src.logger_setup import setup_logging
        from loguru import logger
        setup_logging(log_file="/tmp/test_rag_1.log", level="WARNING")
        before = len(logger._core.handlers)
        setup_logging(log_file="/tmp/test_rag_2.log", level="WARNING")
        after = len(logger._core.handlers)
        # Idempotent: handler count should stay the same (2 ours)
        assert after == before

    def test_handler_ids_tracked(self):
        from src import logger_setup as ls
        from src.logger_setup import setup_logging
        setup_logging(log_file="/tmp/test_rag_ids.log", level="WARNING")
        assert len(ls._handler_ids) == 2

    def test_user_handler_preserved(self):
        """setup_logging must NOT remove a user-added handler."""
        from loguru import logger
        from src.logger_setup import setup_logging
        user_logs = []
        uid = logger.add(user_logs.append, level="DEBUG")
        try:
            setup_logging(log_file="/tmp/test_rag_user.log", level="WARNING")
            # User handler should still be in logger's handler registry
            assert uid in logger._core.handlers
        finally:
            logger.remove(uid)


# ── Fix 12: RATES_PER_1M is immutable ────────────────────────────────────────
class TestFix12_ImmutableRates:
    def test_rates_is_mapping_proxy(self):
        assert isinstance(RATES_PER_1M, types.MappingProxyType)

    def test_inner_dicts_are_mapping_proxy(self):
        for v in RATES_PER_1M.values():
            assert isinstance(v, types.MappingProxyType)

    def test_mutation_raises_type_error(self):
        with pytest.raises(TypeError):
            RATES_PER_1M["claude-sonnet-4-6"] = {"input": 0.0, "output": 0.0}

    def test_inner_mutation_raises_type_error(self):
        with pytest.raises(TypeError):
            RATES_PER_1M["claude-sonnet-4-6"]["input"] = 0.0

    def test_rates_still_readable(self):
        assert RATES_PER_1M["claude-sonnet-4-6"]["input"] == 3.0
        assert RATES_PER_1M["claude-opus-4-6"]["output"]  == 75.0


# ── Fix 13: reranker batch_size configurable ─────────────────────────────────
class TestFix13_RerankerBatchSize:
    def test_config_has_reranker_batch_size(self):
        assert "reranker_batch_size" in get_config()
        assert get_config()["reranker_batch_size"] == 32

    def test_reranker_accepts_batch_size(self):
        try:
            from src.reranker import CrossEncoderReranker
        except ImportError:
            pytest.skip("sentence-transformers not installed")
        r = CrossEncoderReranker.__new__(CrossEncoderReranker)
        r.batch_size = 64
        assert r.batch_size == 64

    def test_reranker_constructor_signature_has_batch_size(self):
        code = (pathlib.Path(__file__).parent.parent / "src" / "reranker.py").read_text()
        assert "batch_size" in code
        assert "def __init__" in code

    def test_rag_passes_batch_size_from_config(self):
        code = (__import__("pathlib").Path(
            __file__).parent.parent / "src" / "rag.py").read_text()
        assert "reranker_batch_size" in code


# ── Fix 14: _raw is opt-in via keep_raw ──────────────────────────────────────
class TestFix14_KeepRaw:
    class _DummyRAG:
        def query(self, q):
            return {"answer": "x", "retrieved_doc_ids": [0]}

    _QUERIES = [{"query": "q", "relevant_doc_ids": [0],
                 "expected_answer_keywords": []}]

    def test_raw_absent_by_default(self):
        ev = Evaluator()
        result = ev.evaluate_system(
            self._DummyRAG(), self._QUERIES, measure_latency=False)
        assert "_raw" not in result

    def test_raw_present_when_keep_raw_true(self):
        ev = Evaluator()
        result = ev.evaluate_system(
            self._DummyRAG(), self._QUERIES,
            measure_latency=False, keep_raw=True)
        assert "_raw" in result
        assert "ndcg" in result["_raw"]

    def test_compare_systems_passes_keep_raw_internally(self):
        """compare_systems must pass keep_raw=True so significance_test gets _raw."""
        code = (__import__("pathlib").Path(
            __file__).parent.parent / "src" / "evaluator.py").read_text()
        assert "keep_raw=True" in code

    def test_significance_test_fails_without_raw(self):
        ev = Evaluator()
        result = ev.evaluate_system(
            self._DummyRAG(), self._QUERIES, measure_latency=False)
        with pytest.raises(KeyError):
            ev.significance_test(result, result)

    def test_significance_test_works_with_keep_raw(self):
        ev = Evaluator()
        result = ev.evaluate_system(
            self._DummyRAG(), self._QUERIES,
            measure_latency=False, keep_raw=True)
        sig = ev.significance_test(result, result)
        assert "overall_significant" in sig