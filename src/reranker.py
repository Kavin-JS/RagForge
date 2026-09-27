"""Cross-encoder reranker — configurable batch size, correct Optional types."""

from typing import List, Optional, Tuple

import numpy as np
from sentence_transformers import CrossEncoder


class CrossEncoderReranker:
    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        batch_size: int = 32,
    ) -> None:
        self.model      = CrossEncoder(model_name)
        self.batch_size = batch_size

    def rerank(
        self,
        query:      str,
        documents:  List[str],
        k:          int           = 5,
        batch_size: Optional[int] = None,   # None-check, not `or` — avoids 0 trap
    ) -> List[Tuple[int, float]]:
        """Score (query, doc) pairs and return top-k (local_index, score)."""
        if not documents:
            return []
        bs     = batch_size if batch_size is not None else self.batch_size
        pairs  = [[query, doc] for doc in documents]
        scores: np.ndarray = self.model.predict(pairs, batch_size=bs)
        top    = np.argsort(scores)[::-1][:k]
        return [(int(i), float(scores[i])) for i in top]
