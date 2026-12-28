"""Adaptive retrieval routing — heuristic complexity scoring + optional LLM tiebreak."""

import re
from typing import Optional

from loguru import logger
from openai import OpenAI

from .llm import BASE_URL, DEFAULT_MODEL, RETRYABLE, answer_text, request
from .retry import with_retry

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

# Plain sums and greetings: no document can help, whatever their digits or punctuation score.
_NO_LOOKUP = re.compile(
    r"\s*(?:(?:what is|what's|calculate|how much is)?\s*(?=.*[\d)]\s*[+*/×÷^%-]\s*[\d.(-])[\d.(-][\d\s.,+*/×÷^%()-]*=?"
    r"|hi|hello|hey|thanks|thank you|bye)\s*[?!.]*\s*",
    re.IGNORECASE,
)


class AdaptiveRetrieval:
    """
    Primary gate  : measure_complexity() < threshold → skip retrieval (free).
    Secondary gate: should_retrieve() — LLM YES/NO (costs one API call).
    """

    def __init__(
        self,
        api_key:    str = "",
        model:      str = DEFAULT_MODEL,
        client:     Optional[OpenAI] = None,
        max_tokens: int = 10,
    ) -> None:
        self.client     = client or OpenAI(api_key=api_key, base_url=BASE_URL)
        self.model      = model
        self.max_tokens = max_tokens

    def measure_complexity(self, query: str) -> float:
        """Pure heuristic — no API call.

        Weights: length 0.3 | acronyms 0.2 | digits 0.2 | punctuation 0.3
        Plain sums and greetings score 0.
        """
        if _NO_LOOKUP.fullmatch(query):
            return 0.0
        words = query.split()
        length          = min(len(words) / 20.0, 1.0)
        has_acronyms    = 1.0 if any(w.isupper() and len(w) > 1 for w in words) else 0.0
        has_numbers     = 1.0 if any(c.isdigit() for c in query) else 0.0
        has_punctuation = 1.0 if ("?" in query or "!" in query) else 0.0
        return min(
            0.3 * length + 0.2 * has_acronyms + 0.2 * has_numbers + 0.3 * has_punctuation,
            1.0,
        )

    @with_retry(max_attempts=3, base_delay=1.0, retryable=RETRYABLE)
    def should_retrieve(self, query: str) -> bool:
        """LLM-based YES/NO classification — secondary, costs an API call."""
        response = self.client.chat.completions.create(
            **request(self.model, _PROMPT.format(query=query), self.max_tokens)
        )
        result = "YES" in answer_text(response).upper()
        logger.debug("should_retrieve | {!r} → {}", query, result)
        return result
