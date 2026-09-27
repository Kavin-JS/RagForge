"""Exponential backoff with full jitter for Anthropic API calls."""

import random
import time
from functools import wraps
from typing import Callable, Optional, Tuple, Type

from loguru import logger


def with_retry(
    max_attempts: int = 4,
    base_delay:   float = 1.0,
    max_delay:    float = 60.0,
    retryable:    Tuple[Type[Exception], ...] = (Exception,),
) -> Callable:
    """Decorator: retry with full-jitter exponential backoff.

    Sleep = uniform(0, min(base_delay * 2^attempt, max_delay)).
    Re-raises the last exception after max_attempts.
    """
    def decorator(fn: Callable) -> Callable:
        @wraps(fn)
        def wrapper(*args, **kwargs):
            last_exc: Optional[Exception] = None
            for attempt in range(max_attempts):
                try:
                    return fn(*args, **kwargs)
                except retryable as exc:
                    last_exc = exc
                    if attempt == max_attempts - 1:
                        break
                    cap   = min(base_delay * (2 ** attempt), max_delay)
                    sleep = random.uniform(0, cap)
                    logger.warning(
                        "Retry {}/{} for {}: {} — sleeping {:.2f}s",
                        attempt + 1, max_attempts, fn.__name__, exc, sleep,
                    )
                    time.sleep(sleep)
            raise last_exc  # type: ignore[misc]
        return wrapper
    return decorator
