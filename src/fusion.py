"""Hybrid retrieval fusion — RRF and weighted score fusion."""

from typing import Dict, List, Tuple


class RankFusion:

    @staticmethod
    def reciprocal_rank_fusion(
        dense:  List[Tuple[int, float]],
        sparse: List[Tuple[int, float]],
        k: int = 60,
    ) -> List[Tuple[int, float]]:
        """Union of both ranked lists; score = Σ 1/(k + rank) across lists."""
        scores: Dict[int, float] = {}
        for ranked in (dense, sparse):
            for rank, (doc_idx, _) in enumerate(ranked):
                scores[doc_idx] = scores.get(doc_idx, 0.0) + 1.0 / (k + rank)
        return sorted(scores.items(), key=lambda x: x[1], reverse=True)

    @staticmethod
    def weighted_fusion(
        dense:         List[Tuple[int, float]],
        sparse:        List[Tuple[int, float]],
        dense_weight:  float = 0.7,
        sparse_weight: float = 0.3,
    ) -> List[Tuple[int, float]]:
        """Normalise each list to [0,1] then combine with weights.

        Raises ValueError for negative weights or weights not summing to 1.0 ±0.01.
        """
        if dense_weight < 0 or sparse_weight < 0:
            raise ValueError(
                f"Weights must be non-negative, got dense={dense_weight}, sparse={sparse_weight}"
            )
        if abs(dense_weight + sparse_weight - 1.0) > 0.01:
            raise ValueError(
                f"Weights must sum to 1.0, got {dense_weight + sparse_weight:.4f}"
            )

        def _norm(results: List[Tuple[int, float]]) -> Dict[int, float]:
            if not results:
                return {}
            mx = max(s for _, s in results) or 1.0
            return {idx: s / mx for idx, s in results}

        dn = _norm(dense)
        sn = _norm(sparse)
        combined = {
            idx: dense_weight * dn.get(idx, 0.0) + sparse_weight * sn.get(idx, 0.0)
            for idx in set(dn) | set(sn)
        }
        return sorted(combined.items(), key=lambda x: x[1], reverse=True)
