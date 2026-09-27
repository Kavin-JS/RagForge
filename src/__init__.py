"""Advanced RAG — production-grade Retrieval-Augmented Generation.

Lightweight imports at package level; heavy ML components load lazily.
"""

from .config        import CONFIG, get_config
from .evaluator     import Evaluator
from .logger_setup  import setup_logging

__all__ = ["CONFIG", "get_config", "Evaluator", "setup_logging"]


def get_rag_classes():
    """Return (AdvancedRAG, BasicRAG) — requires faiss + sentence-transformers."""
    from .rag import AdvancedRAG, BasicRAG
    return AdvancedRAG, BasicRAG
