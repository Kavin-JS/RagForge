"""Evaluator — retrieval metrics, significance testing, exception-safe eval loop."""

import re
import time
from typing import Any, Dict, List

import numpy as np
from loguru import logger
from scipy import stats

_LENGTH_LOW_RATIO  = 0.5
_LENGTH_HIGH_RATIO = 2.0
_PENALTY_TOO_SHORT = 0.5   # < 50% of target: too brief, likely missing content
_PENALTY_TOO_LONG  = 0.7   # > 200% of target: verbose but still usable


class Evaluator:

    def __init__(self) -> None:
        self.results: List[Dict] = []   # not populated by evaluate_system; use return values

    # ── metrics ───────────────────────────────────────────────────────── #

    @staticmethod
    def compute_ndcg(predicted: List[int], relevant: List[int], k: int = 5) -> float:
        if not relevant:
            return 0.0
        relevant_set = set(relevant)
        dcg  = sum(1.0 / np.log2(i + 2)
                   for i, d in enumerate(predicted[:k]) if d in relevant_set)
        idcg = sum(1.0 / np.log2(i + 2) for i in range(min(k, len(relevant_set))))
        return 0.0 if idcg == 0.0 else dcg / idcg

    @staticmethod
    def compute_mrr(predicted: List[int], relevant: List[int], k: int = 5) -> float:
        relevant_set = set(relevant)
        for rank, doc in enumerate(predicted[:k], start=1):
            if doc in relevant_set:
                return 1.0 / rank
        return 0.0

    @staticmethod
    def compute_precision(predicted: List[int], relevant: List[int], k: int = 5) -> float:
        if not predicted:
            return 0.0
        relevant_set = set(relevant)
        return sum(1 for d in predicted[:k] if d in relevant_set) / k

    @staticmethod
    def compute_recall(predicted: List[int], relevant: List[int], k: int = 5) -> float:
        if not relevant:
            return 0.0
        relevant_set = set(relevant)
        return sum(1 for d in predicted[:k] if d in relevant_set) / len(relevant)

    @staticmethod
    def compute_map(predicted: List[int], relevant: List[int], k: int = 5) -> float:
        if not relevant:
            return 0.0
        relevant_set = set(relevant)
        hits, s = 0, 0.0
        for i, doc in enumerate(predicted[:k], start=1):
            if doc in relevant_set:
                hits += 1
                s += hits / i
        return s / len(relevant)

    @staticmethod
    def compute_answer_accuracy(answer: str, keywords: List[str]) -> float:
        """Fraction of keywords found as whole words in the answer (case-insensitive)."""
        if not keywords:
            return 0.0
        lower = answer.lower()
        return sum(
            1 for kw in keywords
            if re.search(r"\b" + re.escape(kw.lower()) + r"\b", lower)
        ) / len(keywords)

    @staticmethod
    def compute_answer_length_penalty(answer: str, target_length: int = 200) -> float:
        """[0, 50% target) → 0.5 | [50%, 200%] → 1.0 | (200%, ∞) → 0.7"""
        wc = len(answer.split())
        if wc < target_length * _LENGTH_LOW_RATIO:
            return _PENALTY_TOO_SHORT
        if wc > target_length * _LENGTH_HIGH_RATIO:
            return _PENALTY_TOO_LONG
        return 1.0

    def compute_latency_stats(self, latencies: List[float]) -> Dict:
        if not latencies:
            raise ValueError("latencies list must not be empty")
        arr = np.array(latencies)
        return {
            "p50":  float(np.percentile(arr, 50)),
            "p95":  float(np.percentile(arr, 95)),
            "p99":  float(np.percentile(arr, 99)),
            "mean": float(np.mean(arr)),
            "std":  float(np.std(arr)),
        }

    # ── evaluate_system ───────────────────────────────────────────────── #

    def evaluate_system(
        self,
        rag_system:      Any,
        test_queries:    List[Dict],
        k:               int  = 5,
        measure_latency: bool = True,
        log_interval:    int  = 50,
        keep_raw:        bool = False,
    ) -> Dict:
        if not test_queries:
            raise ValueError("test_queries must not be empty")

        ndcg_s, mrr_s, prec_s, rec_s, map_s = [], [], [], [], []
        kw_s, len_s, lats, errors = [], [], [], []
        logger.info("evaluate_system | queries={} k={}", len(test_queries), k)

        for i, qobj in enumerate(test_queries):
            if (i + 1) % log_interval == 0:
                logger.info("  Progress {}/{}", i + 1, len(test_queries))
            q        = qobj["query"]
            relevant = qobj.get("relevant_doc_ids", [])
            keywords = qobj.get("expected_answer_keywords", [])

            try:
                t0      = time.time()
                result  = rag_system.query(q)
                elapsed = time.time() - t0
            except Exception as exc:
                logger.warning("Query {} failed: {} — skipping", i, exc)
                errors.append({"index": i, "query": q, "error": str(exc)})
                continue

            predicted = result.get("retrieved_doc_ids", [])
            answer    = result.get("answer", "")

            ndcg_s.append(self.compute_ndcg(predicted, relevant, k=k))
            mrr_s.append(self.compute_mrr(predicted, relevant, k=k))
            prec_s.append(self.compute_precision(predicted, relevant, k=k))
            rec_s.append(self.compute_recall(predicted, relevant, k=k))
            map_s.append(self.compute_map(predicted, relevant, k=k))
            kw_s.append(self.compute_answer_accuracy(answer, keywords))
            len_s.append(self.compute_answer_length_penalty(answer))
            if measure_latency:
                lats.append(elapsed)

        if not ndcg_s:
            raise RuntimeError("All queries failed — no results to aggregate")

        def _s(v: List[float]) -> Dict:
            a = np.array(v)
            return {"mean": float(np.mean(a)), "std": float(np.std(a)),
                    "min":  float(np.min(a)),  "max": float(np.max(a))}

        output: Dict = {
            "retrieval": {
                f"ndcg@{k}":      _s(ndcg_s),
                f"mrr@{k}":       _s(mrr_s),
                f"precision@{k}": _s(prec_s),
                f"recall@{k}":    _s(rec_s),
                f"map@{k}":       _s(map_s),
            },
            "answer_quality": {
                "keyword_accuracy": {"mean": float(np.mean(kw_s)), "std": float(np.std(kw_s))},
                "length_penalty":   {"mean": float(np.mean(len_s)), "std": float(np.std(len_s))},
            },
            "_k":    k,
            "errors": errors,
        }
        if keep_raw:
            output["_raw"] = {
                "ndcg": ndcg_s, "mrr": mrr_s, "precision": prec_s,
                "recall": rec_s, "map": map_s,
            }
        if measure_latency and lats:
            output["latency"] = self.compute_latency_stats(lats)

        logger.info("evaluate_system DONE | ndcg@{}={:.4f} mrr@{}={:.4f} errors={}",
                    k, output["retrieval"][f"ndcg@{k}"]["mean"],
                    k, output["retrieval"][f"mrr@{k}"]["mean"], len(errors))
        return output

    # ── significance testing ──────────────────────────────────────────── #

    @staticmethod
    def significance_test(
        basic_results:    Dict,
        advanced_results: Dict,
        alpha:            float = 0.05,
    ) -> Dict:
        metrics = ["ndcg", "mrr", "precision", "recall", "map"]
        out: Dict = {"alpha": alpha, "tests": {}}
        k = basic_results.get("_k", 5)
        for metric in metrics:
            b_raw = basic_results["_raw"][metric]
            a_raw = advanced_results["_raw"][metric]
            t_stat, p_val = stats.ttest_rel(a_raw, b_raw)
            significant   = bool(p_val < alpha)
            improvement   = (np.mean(a_raw) - np.mean(b_raw)) / max(np.mean(b_raw), 1e-9) * 100
            key = f"{metric}@{k}"
            out["tests"][key] = {
                "t_statistic":   float(t_stat),
                "p_value":       float(p_val),
                "significant":   significant,
                "improvement_%": float(improvement),
            }
            logger.info("Sig | {} t={:.3f} p={:.4f} {} {:.1f}%",
                        key, t_stat, p_val, "✓" if significant else "✗", improvement)
        out["overall_significant"] = out["tests"][f"ndcg@{k}"]["significant"]
        return out

    # ── compare systems ───────────────────────────────────────────────── #

    def compare_systems(
        self,
        basic_rag:       Any,
        advanced_rag:    Any,
        test_queries:    List[Dict],
        k:               int  = 5,
        measure_latency: bool = True,
        log_interval:    int  = 50,
    ) -> Dict:
        logger.info("compare_systems | queries={}", len(test_queries))
        kw = dict(k=k, measure_latency=measure_latency, log_interval=log_interval, keep_raw=True)
        logger.info("=== BasicRAG ===")
        b = self.evaluate_system(basic_rag,    test_queries, **kw)
        logger.info("=== AdvancedRAG ===")
        a = self.evaluate_system(advanced_rag, test_queries, **kw)
        sig = self.significance_test(b, a)

        def pct(m: str) -> float:
            bv = b["retrieval"][m]["mean"]
            av = a["retrieval"][m]["mean"]
            return (av - bv) / bv * 100 if bv else 0.0

        metrics = [f"ndcg@{k}", f"mrr@{k}", f"precision@{k}", f"recall@{k}", f"map@{k}"]
        return {
            "basic_rag":    b,
            "advanced_rag": a,
            "improvements": {m: pct(m) for m in metrics},
            "significance": sig,
        }
