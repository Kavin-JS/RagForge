"""Dense retrieval — FAISS L2 index with persistence (save/load)."""

from pathlib import Path
from typing import List, Optional, Tuple

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


class DenseRetrieval:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model      = SentenceTransformer(model_name)
        self.index:      Optional[faiss.IndexFlatL2] = None
        self.embeddings: Optional[np.ndarray]        = None

    def build_index(self, documents: List[str], index_dir: Optional[str] = None) -> None:
        """Encode documents and build a FAISS L2 index.

        Args:
            documents: Non-empty list of document strings.
            index_dir: If given, save index + embeddings here after building
                       so cold starts can use load() instead of re-encoding.
        """
        if not documents:
            raise ValueError("documents must not be empty")
        self.embeddings = self.model.encode(
            documents, batch_size=32, show_progress_bar=True, convert_to_numpy=True,
        ).astype(np.float32)
        self.index = faiss.IndexFlatL2(self.embeddings.shape[1])
        self.index.add(self.embeddings)
        if index_dir:
            self.save(index_dir)

    def save(self, index_dir: str) -> None:
        """Persist FAISS index and embeddings to disk — avoids re-encoding on restart."""
        d = Path(index_dir)
        d.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(d / "index.faiss"))
        np.save(str(d / "embeddings.npy"), self.embeddings)

    def load(self, index_dir: str) -> None:
        """Load a previously saved index — fast cold start."""
        d = Path(index_dir)
        idx_path = d / "index.faiss"
        emb_path = d / "embeddings.npy"
        if not idx_path.exists() or not emb_path.exists():
            raise FileNotFoundError(f"No saved index found in {index_dir}")
        self.index      = faiss.read_index(str(idx_path))
        self.embeddings = np.load(str(emb_path))

    def retrieve(self, query: str, k: int = 20) -> List[Tuple[int, float]]:
        if self.index is None:
            raise RuntimeError("Call build_index() or load() before retrieve()")
        q = self.model.encode([query], convert_to_numpy=True).astype(np.float32)
        distances, indices = self.index.search(q, k)
        return [
            (int(idx), 1.0 / (1.0 + float(dist)))
            for dist, idx in zip(distances[0], indices[0])
            if idx >= 0
        ]
