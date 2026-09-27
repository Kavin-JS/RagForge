"""Token usage tracking — immutable rate table, validated input, real query count."""

import types
from typing import Dict, Optional

from loguru import logger

_RATES_RAW = {
    "claude-sonnet-4-6": {"input": 3.0,   "output": 15.0},
    "claude-opus-4-6":   {"input": 15.0,  "output": 75.0},
    "claude-haiku-4-5":  {"input": 0.25,  "output": 1.25},
}
RATES_PER_1M = types.MappingProxyType(
    {k: types.MappingProxyType(v) for k, v in _RATES_RAW.items()}
)


class TokenCounter:
    def __init__(self, model: str = "claude-sonnet-4-6") -> None:
        self.model                = model
        self.total_input_tokens:  int = 0
        self.total_output_tokens: int = 0
        self._api_call_count:     int = 0   # only real API calls, not cache hits

    def add_usage(self, input_tokens: int, output_tokens: int) -> None:
        """Record token usage from one API response. Validates non-negative values."""
        if input_tokens < 0 or output_tokens < 0:
            raise ValueError(
                f"Token counts must be non-negative, got input={input_tokens}, output={output_tokens}"
            )
        self.total_input_tokens  += input_tokens
        self.total_output_tokens += output_tokens
        self._api_call_count     += 1        # increment here, not in query()

    def get_cost(self, model: Optional[str] = None) -> float:
        m     = model or self.model
        rates = RATES_PER_1M.get(m)
        if rates is None:
            logger.warning("Unknown model '{}' — falling back to sonnet pricing", m)
            rates = RATES_PER_1M["claude-sonnet-4-6"]
        return (self.total_input_tokens  / 1e6) * rates["input"] + \
               (self.total_output_tokens / 1e6) * rates["output"]

    def get_summary(self) -> Dict:
        cost = self.get_cost(self.model)
        avg  = (cost / self._api_call_count) if self._api_call_count > 0 else 0.0
        return {
            "total_input_tokens":  self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "estimated_cost_usd":  cost,
            "api_call_count":      self._api_call_count,
            "avg_cost_per_api_call": avg,
        }
