"""BM25 sparse retrieval — stores a copy of documents, correct Optional type."""

from typing import List, Optional, Tuple

import numpy as np
from rank_bm25 import BM25Okapi


class SparseRetrieval:
    def __init__(self) -> None:
        self.bm25:      Optional[BM25Okapi] = None
        self.documents: List[str]           = []

    def build_index(self, documents: List[str]) -> None:
        if not documents:
            raise ValueError("documents must not be empty")
        self.documents = list(documents)          # copy, not reference
        self.bm25      = BM25Okapi([doc.lower().split() for doc in self.documents])

    def retrieve(self, query: str, k: int = 20) -> List[Tuple[int, float]]:
        if self.bm25 is None:
            raise RuntimeError("build_index() must be called before retrieve()")
        scores: np.ndarray = self.bm25.get_scores(query.lower().split())
        top = np.argsort(scores)[::-1][:k]
        return [(int(i), float(scores[i])) for i in top]
