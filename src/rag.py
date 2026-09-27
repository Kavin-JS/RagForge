"""AdvancedRAG and BasicRAG — production-hardened pipeline."""

import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from anthropic import Anthropic, APIError, APITimeoutError, RateLimitError
from loguru import logger

from .adaptive        import AdaptiveRetrieval
from .cache           import RAGCache
from .dense_retrieval  import DenseRetrieval
from .document_store   import DocumentStore
from .fusion           import RankFusion
from .reranker         import CrossEncoderReranker
from .retry            import with_retry
from .sparse_retrieval import SparseRetrieval
from .summarizer       import HierarchicalSummarizer
from .token_counter    import TokenCounter

_RETRYABLE = (APIError, APITimeoutError, RateLimitError)

_CONTEXT_PROMPT = (
    "Answer the question based on the provided context.\n"
    "If the context doesn't contain relevant information, say so.\n\n"
    "Context:\n{context}\n\nQuestion: {query}\n\nAnswer:"
)
_DIRECT_PROMPT = "Answer this question concisely: {query}"


class AdvancedRAG:
    """
    Pipeline: cache → complexity gate → dense+sparse → RRF → cross-encoder → summarise → generate

    Key design choices
    ──────────────────
    • One shared Anthropic client passed to all sub-components (single connection pool).
    • Separate latency buckets for cache hits vs real queries (accurate capacity planning).
    • Token usage counted only on actual API calls, not cache hits.
    • Configurable via a single dict; all keys are consumed (no dead config).
    """

    def __init__(self, config: Dict, doc_store: Optional[DocumentStore] = None) -> None:
        api_key = config["api_key"]
        model   = config.get("llm_model", "claude-sonnet-4-6")

        # Single shared client — one connection pool
        self._client = Anthropic(api_key=api_key)

        self.document_store = doc_store or self._load_store(config)
        logger.info("Building indexes ({} docs)…", len(self.document_store))

        self.dense_retriever  = DenseRetrieval(config.get("embedding_model", "all-MiniLM-L6-v2"))
        self.sparse_retriever = SparseRetrieval()
        self.dense_retriever.build_index(self.document_store.documents)
        self.sparse_retriever.build_index(self.document_store.documents)

        self.reranker = CrossEncoderReranker(
            config.get("reranker_model", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
            batch_size=config.get("reranker_batch_size", 32),
        )
        self.adaptive = AdaptiveRetrieval(
            model=model, client=self._client,
            max_tokens=config.get("adaptive_max_tokens", 10),
        )
        self.summarizer = HierarchicalSummarizer(
            model=model, client=self._client,
            chunk_max_tokens=config.get("summarize_chunk_max_tokens", 200),
            doc_max_tokens=config.get("summarize_doc_max_tokens",     300),
            group_max_tokens=config.get("summarize_group_max_tokens", 400),
            final_max_tokens=config.get("summarize_final_max_tokens", 500),
            chunk_size=config.get("summarize_chunk_size", 1000),
            levels=config.get("summarize_levels", 2),
        )
        self.cache  = RAGCache(
            ttl_hours=config.get("cache_ttl_hours", 24),
            max_size=config.get("cache_max_size"),   # None = unbounded
        )
        self.tokens = TokenCounter(model=model)

        self.model              = model
        self.dense_k            = config.get("dense_k", 20)
        self.sparse_k           = config.get("sparse_k", 20)
        self.candidate_k        = config.get("candidate_k",
                                             max(config.get("dense_k", 20),
                                                 config.get("sparse_k", 20)))
        self.rerank_k           = config.get("rerank_k", 5)
        self.rrf_k              = config.get("rrf_k", 60)
        self.threshold          = config.get("complexity_threshold", 0.3)
        self.max_tokens_direct  = config.get("direct_gen_max_tokens", 500)
        self.max_tokens_context = config.get("context_gen_max_tokens", 1000)
        self.max_context_tokens = config.get("max_context_tokens", 8000)

        # Separate latency buckets — cache hits ≠ real queries for capacity planning
        self._api_latencies:    List[float] = []
        self._cache_latencies:  List[float] = []
        self._count_total:      int = 0
        self._count_retrieval:  int = 0
        self._count_direct:     int = 0
        self._count_cache:      int = 0

        self.health_check()

    @staticmethod
    def _load_store(config: Dict) -> DocumentStore:
        store = DocumentStore()
        store.load_from_json(config["documents_path"])
        return store

    def health_check(self) -> None:
        errors = []
        if len(self.document_store) == 0:
            errors.append("DocumentStore is empty")
        if self.dense_retriever.index is None:
            errors.append("DenseRetrieval index not built")
        if self.sparse_retriever.bm25 is None:
            errors.append("SparseRetrieval index not built")
        if not self._client.api_key:
            errors.append("ANTHROPIC_API_KEY not set")
        if errors:
            for e in errors:
                logger.error("Health check FAILED: {}", e)
            raise RuntimeError("AdvancedRAG health check failed:\n" + "\n".join(errors))
        logger.info("Health check PASSED — {} docs ready", len(self.document_store))

    @staticmethod
    def _validate_query(user_query) -> str:
        if user_query is None:
            raise ValueError("query must not be None")
        if not isinstance(user_query, str):
            raise TypeError(f"query must be str, got {type(user_query).__name__}")
        stripped = user_query.strip()
        if not stripped:
            raise ValueError("query must not be empty or whitespace-only")
        return stripped

    def query(self, user_query) -> Dict:
        query = self._validate_query(user_query)
        t0    = time.time()
        self._count_total += 1

        cached = self.cache.get(query)
        if cached is not None:
            elapsed = time.time() - t0
            self._cache_latencies.append(elapsed)
            self._count_cache += 1
            logger.info("CACHE HIT | {:.3f}s {!r}", elapsed, query[:80])
            return {**cached, "source": "cache"}

        complexity = self.adaptive.measure_complexity(query)

        if complexity < self.threshold:
            answer = self._direct_generation(query)
            self._count_direct += 1
            response = {
                "answer": answer, "source": "direct_generation",
                "used_retrieval": False, "retrieved_docs": 0,
                "retrieved_doc_ids": [], "complexity": complexity,
            }
        else:
            retrieved = self.retrieve_and_rerank(query)
            if not retrieved:
                logger.warning("retrieve_and_rerank returned 0 results — fallback to direct")
                answer = self._direct_generation(query)
                self._count_direct += 1
                response = {
                    "answer": answer, "source": "direct_generation",
                    "used_retrieval": False, "retrieved_docs": 0,
                    "retrieved_doc_ids": [], "complexity": complexity,
                }
            else:
                doc_ids = [idx for idx, _ in retrieved]
                docs    = [self.document_store.documents[i] for i in doc_ids]
                context = self.summarizer.summarize_if_needed(docs, self.max_context_tokens)
                answer  = self.generate_with_context(query, context)
                self._count_retrieval += 1
                response = {
                    "answer": answer, "source": "retrieval_generation",
                    "used_retrieval": True, "retrieved_docs": len(docs),
                    "retrieved_doc_ids": doc_ids, "complexity": complexity,
                }

        self.cache.set(query, response)
        elapsed = time.time() - t0
        self._api_latencies.append(elapsed)
        logger.info("QUERY | src={} cplx={:.2f} docs={} {:.3f}s {!r}",
                    response["source"], complexity,
                    response.get("retrieved_docs", 0), elapsed, query[:80])
        return response

    def retrieve_and_rerank(
        self,
        query:       str,
        k_dense:     Optional[int] = None,
        k_sparse:    Optional[int] = None,
        k_final:     Optional[int] = None,
        candidate_k: Optional[int] = None,
    ) -> List[Tuple[int, float]]:
        kd  = self.dense_k     if k_dense     is None else k_dense
        ks  = self.sparse_k    if k_sparse    is None else k_sparse
        kf  = self.rerank_k    if k_final     is None else k_final
        kc  = self.candidate_k if candidate_k is None else candidate_k

        dense_r  = self.dense_retriever.retrieve(query, k=kd)
        sparse_r = self.sparse_retriever.retrieve(query, k=ks)
        fused    = RankFusion.reciprocal_rank_fusion(dense_r, sparse_r, k=self.rrf_k)

        cand_idx  = [idx for idx, _ in fused[:kc]]
        cand_docs = [self.document_store.documents[i] for i in cand_idx]
        reranked  = self.reranker.rerank(query, cand_docs, k=kf)
        return [(cand_idx[li], score) for li, score in reranked]

    @with_retry(max_attempts=4, base_delay=1.0, retryable=_RETRYABLE)
    def _direct_generation(self, query: str) -> str:
        r = self._client.messages.create(
            model=self.model, max_tokens=self.max_tokens_direct,
            messages=[{"role": "user", "content": _DIRECT_PROMPT.format(query=query)}],
        )
        self.tokens.add_usage(r.usage.input_tokens, r.usage.output_tokens)
        return r.content[0].text

    @with_retry(max_attempts=4, base_delay=1.0, retryable=_RETRYABLE)
    def generate_with_context(self, query: str, context: str) -> str:
        """Public — allows custom retrieval + this generation step."""
        r = self._client.messages.create(
            model=self.model, max_tokens=self.max_tokens_context,
            messages=[{"role": "user", "content": _CONTEXT_PROMPT.format(
                context=context, query=query)}],
        )
        self.tokens.add_usage(r.usage.input_tokens, r.usage.output_tokens)
        return r.content[0].text

    def session_stats(self) -> Dict:
        """Return per-session counters, latency percentiles, cache stats, and token spend.

        Latency is split: api_latency (real queries) vs cache_latency (hits).
        This gives accurate p95 for capacity planning without cache-hit noise.
        """
        def _lats(lst: List[float]) -> Optional[Dict]:
            if not lst:
                return None
            a = np.array(lst)
            return {"p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)),
                    "p99": float(np.percentile(a, 99)), "mean": float(np.mean(a))}

        cache  = self.cache.get_stats()
        out: Dict = {
            "query_count":     self._count_total,
            "retrieval_count": self._count_retrieval,
            "direct_count":    self._count_direct,
            "cache_count":     self._count_cache,
            "cache": {"hits": cache["hits"], "misses": cache["misses"],
                      "hit_rate_%": cache["hit_rate"]},
            "tokens": self.tokens.get_summary(),
        }
        api_lats   = _lats(self._api_latencies)
        cache_lats = _lats(self._cache_latencies)
        if api_lats:
            out["api_latency"]   = api_lats
        if cache_lats:
            out["cache_latency"] = cache_lats
        return out


class BasicRAG:
    """Dense-only baseline — no fusion, reranking, adaptive routing, cache, or summarisation."""

    def __init__(self, config: Dict) -> None:
        api_key = config["api_key"]
        self.document_store  = AdvancedRAG._load_store(config)
        self.dense_retriever = DenseRetrieval(config.get("embedding_model", "all-MiniLM-L6-v2"))
        self.dense_retriever.build_index(self.document_store.documents)
        self._client    = Anthropic(api_key=api_key)
        self.model      = config.get("llm_model", "claude-sonnet-4-6")
        self.max_tokens = config.get("context_gen_max_tokens", 1000)
        self.k          = config.get("rerank_k", 5)

    def query(self, user_query) -> Dict:
        query   = AdvancedRAG._validate_query(user_query)
        results = self.dense_retriever.retrieve(query, k=self.k)
        doc_ids = [i for i, _ in results]
        docs    = [self.document_store.documents[i] for i in doc_ids]
        answer  = self.generate_with_context(query, "\n\n".join(docs))
        return {"answer": answer, "source": "retrieval_generation",
                "used_retrieval": True, "retrieved_docs": len(docs),
                "retrieved_doc_ids": doc_ids}

    @with_retry(max_attempts=4, base_delay=1.0, retryable=_RETRYABLE)
    def generate_with_context(self, query: str, context: str) -> str:
        r = self._client.messages.create(
            model=self.model, max_tokens=self.max_tokens,
            messages=[{"role": "user", "content": _CONTEXT_PROMPT.format(
                context=context, query=query)}],
        )
        return r.content[0].text
