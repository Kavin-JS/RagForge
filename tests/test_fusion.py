"""Unit tests for RankFusion (RRF and weighted fusion)."""

import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.fusion import RankFusion


# ─── helpers ─────────────────────────────────────────────────────────────────

def make_ranked(ids_and_scores):
    return [(idx, score) for idx, score in ids_and_scores]


# ─── RRF ─────────────────────────────────────────────────────────────────────

class TestReciprocalRankFusion:
    def test_output_contains_all_unique_ids(self):
        dense  = make_ranked([(0, 0.9), (1, 0.8), (2, 0.7)])
        sparse = make_ranked([(1, 15), (3, 12), (0, 10)])
        result = RankFusion.reciprocal_rank_fusion(dense, sparse)
        ids = {idx for idx, _ in result}
        assert ids == {0, 1, 2, 3}

    def test_sorted_descending(self):
        dense  = make_ranked([(0, 0.9), (1, 0.5)])
        sparse = make_ranked([(0, 10), (1, 5)])
        result = RankFusion.reciprocal_rank_fusion(dense, sparse)
        scores = [s for _, s in result]
        assert scores == sorted(scores, reverse=True)

    def test_union_of_disjoint_lists(self):
        dense  = make_ranked([(0, 0.9), (1, 0.8)])
        sparse = make_ranked([(2, 10), (3, 8)])
        result = RankFusion.reciprocal_rank_fusion(dense, sparse)
        ids = {idx for idx, _ in result}
        assert ids == {0, 1, 2, 3}

    def test_doc_in_both_lists_scores_higher_than_doc_in_one(self):
        # doc 0 in both; doc 5 only in dense
        dense  = make_ranked([(0, 0.9), (5, 0.8)])
        sparse = make_ranked([(0, 10), (6, 8)])
        result = RankFusion.reciprocal_rank_fusion(dense, sparse)
        scores = dict(result)
        assert scores[0] > scores[5]

    def test_rrf_score_formula(self):
        """Verify 1/(k+rank) formula for a simple case."""
        dense  = make_ranked([(0, 1.0)])
        sparse = make_ranked([(0, 1.0)])
        result = RankFusion.reciprocal_rank_fusion(dense, sparse, k=60)
        _, score = result[0]
        expected = 1.0 / (60 + 0) + 1.0 / (60 + 0)
        assert abs(score - expected) < 1e-9

    def test_empty_dense_list(self):
        sparse = make_ranked([(1, 10), (2, 8)])
        result = RankFusion.reciprocal_rank_fusion([], sparse)
        ids = {idx for idx, _ in result}
        assert ids == {1, 2}

    def test_empty_sparse_list(self):
        dense = make_ranked([(0, 0.9), (1, 0.5)])
        result = RankFusion.reciprocal_rank_fusion(dense, [])
        ids = {idx for idx, _ in result}
        assert ids == {0, 1}

    def test_both_empty(self):
        result = RankFusion.reciprocal_rank_fusion([], [])
        assert result == []

    def test_custom_k_parameter(self):
        dense  = make_ranked([(0, 0.9)])
        sparse = make_ranked([(0, 10)])
        result_k1  = RankFusion.reciprocal_rank_fusion(dense, sparse, k=1)
        result_k100 = RankFusion.reciprocal_rank_fusion(dense, sparse, k=100)
        score_k1   = result_k1[0][1]
        score_k100 = result_k100[0][1]
        # smaller k → higher score (less dampening)
        assert score_k1 > score_k100


# ─── Weighted Fusion ─────────────────────────────────────────────────────────

class TestWeightedFusion:
    def test_output_contains_all_unique_ids(self):
        dense  = make_ranked([(0, 0.9), (1, 0.6)])
        sparse = make_ranked([(2, 10), (0, 8)])
        result = RankFusion.weighted_fusion(dense, sparse)
        ids = {idx for idx, _ in result}
        assert ids == {0, 1, 2}

    def test_sorted_descending(self):
        dense  = make_ranked([(0, 1.0), (1, 0.5), (2, 0.2)])
        sparse = make_ranked([(0, 10), (1, 5), (2, 1)])
        result = RankFusion.weighted_fusion(dense, sparse)
        scores = [s for _, s in result]
        assert scores == sorted(scores, reverse=True)

    def test_scores_between_0_and_1(self):
        dense  = make_ranked([(0, 0.9), (1, 0.5)])
        sparse = make_ranked([(0, 20), (1, 10)])
        result = RankFusion.weighted_fusion(dense, sparse)
        for _, score in result:
            assert 0.0 <= score <= 1.0 + 1e-9  # allow floating point tolerance

    def test_zero_max_score_guard(self):
        """Guard against division by zero when all scores are 0."""
        dense  = make_ranked([(0, 0.0), (1, 0.0)])
        sparse = make_ranked([(0, 0.0)])
        # Should not raise
        result = RankFusion.weighted_fusion(dense, sparse)
        assert len(result) > 0

    def test_empty_dense_list(self):
        sparse = make_ranked([(1, 10), (2, 8)])
        result = RankFusion.weighted_fusion([], sparse)
        ids = {idx for idx, _ in result}
        assert ids == {1, 2}

    def test_weight_influence(self):
        """Higher dense_weight should make dense top doc dominate."""
        dense  = make_ranked([(99, 1.0), (1, 0.0)])
        sparse = make_ranked([(1, 1.0), (99, 0.0)])
        result = RankFusion.weighted_fusion(dense, sparse, dense_weight=0.9, sparse_weight=0.1)
        top_idx = result[0][0]
        assert top_idx == 99
