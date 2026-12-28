"""NVIDIA API access — the one place that knows the endpoint and request format."""

from typing import Dict

from openai import APIError, APITimeoutError, RateLimitError

BASE_URL      = "https://integrate.api.nvidia.com/v1"
DEFAULT_MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"
RETRYABLE     = (APIError, APITimeoutError, RateLimitError)


def request(model: str, prompt: str, max_tokens: int) -> Dict:
    """Arguments for client.chat.completions.create()."""
    return {
        "model":      model,
        "max_tokens": max_tokens,
        "temperature": 0,   # steadier YES/NO routing and factual answers
        "messages":   [{"role": "user", "content": prompt}],
        # Nemotron thinks by default, which would use up the small token budgets here.
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
    }


def answer_text(response) -> str:
    """The reply text. Raises on an empty reply so it is never cached as an answer."""
    text = response.choices[0].message.content
    if not text:
        raise RuntimeError("The model returned an empty reply")
    return text
