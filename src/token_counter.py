"""Token usage tracking — immutable rate table, validated input, real query count."""

import types
from typing import Dict, Optional

from loguru import logger

from .llm import DEFAULT_MODEL

_RATES_RAW = {
    DEFAULT_MODEL: {"input": 0.0, "output": 0.0},   # free trial endpoint; add paid models here
}
RATES_PER_1M = types.MappingProxyType(
    {k: types.MappingProxyType(v) for k, v in _RATES_RAW.items()}
)


class TokenCounter:
    def __init__(self, model: str = DEFAULT_MODEL) -> None:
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
            logger.warning("No price listed for model '{}' — its cost is reported as 0", m)
            return 0.0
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
