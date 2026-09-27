"""Centralised loguru configuration — absolute log path, surgical handler removal."""

import sys
from pathlib import Path
from typing import List

from loguru import logger

_LOG_DIR     = Path(__file__).parent.parent / "logs"
_handler_ids: List[int] = []


def setup_logging(
    log_file:  str  = str(_LOG_DIR / "rag.log"),  # absolute default
    level:     str  = "INFO",
    rotation:  str  = "10 MB",
    retention: str  = "7 days",
    serialize: bool = False,
) -> None:
    """Configure stderr (coloured) + rotating file sink.

    Safe to call multiple times — removes only handlers this function added,
    never third-party or user-added handlers.
    """
    global _handler_ids
    for hid in _handler_ids:
        try:
            logger.remove(hid)
        except ValueError:
            pass
    _handler_ids.clear()

    stderr_id = logger.add(
        sys.stderr,
        level=level,
        colorize=True,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{line}</cyan> — "
            "<level>{message}</level>"
        ),
    )
    _handler_ids.append(stderr_id)

    Path(log_file).parent.mkdir(parents=True, exist_ok=True)
    file_id = logger.add(
        log_file, level="DEBUG", rotation=rotation,
        retention=retention, serialize=serialize, enqueue=True,
    )
    _handler_ids.append(file_id)
    logger.info("Logging initialised | level={} file={}", level, log_file)
