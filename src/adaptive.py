"""Adaptive retrieval routing — heuristic complexity scoring + optional LLM tiebreak."""

from typing import Optional

from anthropic import Anthropic, APIError, APITimeoutError, RateLimitError
from loguru import logger

from .retry import with_retry

_RETRYABLE = (APIError, APITimeoutError, RateLimitError)

_PROMPT = """\
Determine if this query requires factual information retrieval from a database.
Answer ONLY with YES or NO.

Examples:
- "What is 2+2?" → NO
- "What is the capital of France?" → NO
- "How do Python list comprehensions work?" → YES
- "Latest AI research 2024" → YES

Query: {query}

Answer:"""


class AdaptiveRetrieval:
    """
    Primary gate  : measure_complexity() < threshold → skip retrieval (free).
    Secondary gate: should_retrieve() — LLM YES/NO (costs one API call).
    """

    def __init__(
        self,
        api_key:    str = "",
        model:      str = "claude-sonnet-4-6",
        client:     Optional[Anthropic] = None,
        max_tokens: int = 10,
    ) -> None:
        self.client     = client or Anthropic(api_key=api_key)
        self.model      = model
        self.max_tokens = max_tokens

    def measure_complexity(self, query: str) -> float:
        """Pure heuristic — no API call.

        Weights: length 0.3 | acronyms 0.2 | digits 0.2 | punctuation 0.3
        """
        words = query.split()
        length          = min(len(words) / 20.0, 1.0)
        has_acronyms    = 1.0 if any(w.isupper() and len(w) > 1 for w in words) else 0.0
        has_numbers     = 1.0 if any(c.isdigit() for c in query) else 0.0
        has_punctuation = 1.0 if ("?" in query or "!" in query) else 0.0
        return min(
            0.3 * length + 0.2 * has_acronyms + 0.2 * has_numbers + 0.3 * has_punctuation,
            1.0,
        )

    @with_retry(max_attempts=3, base_delay=1.0, retryable=_RETRYABLE)
    def should_retrieve(self, query: str) -> bool:
        """LLM-based YES/NO classification — secondary, costs an API call."""
        response = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            messages=[{"role": "user", "content": _PROMPT.format(query=query)}],
        )
        result = "YES" in response.content[0].text.upper()
        logger.debug("should_retrieve | {!r} → {}", query, result)
        return result
