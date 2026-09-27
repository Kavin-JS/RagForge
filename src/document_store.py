"""Document store — load guard, blank-text filter, __len__, loguru."""

import json
from typing import Dict, List, Tuple

from loguru import logger


class DocumentStore:
    def __init__(self) -> None:
        self.documents: List[str] = []
        self.metadata:  List[Dict] = []
        self._loaded: bool = False

    def load_from_json(self, filepath: str) -> None:
        """Load [{text, source?, url?, category?}] from a JSON file.

        Raises RuntimeError if called more than once on the same instance.
        Silently skips records with blank text and logs a warning per skip.
        """
        if self._loaded:
            raise RuntimeError(
                "DocumentStore already loaded. Create a new instance to load different data."
            )
        with open(filepath, "r", encoding="utf-8") as f:
            records = json.load(f)

        skipped = 0
        for i, record in enumerate(records):
            text = record.get("text", "") if isinstance(record, dict) else str(record)
            if not text or not text.strip():
                logger.warning("Skipping record {} in {} — blank text", i, filepath)
                skipped += 1
                continue
            self.documents.append(text)
            self.metadata.append({
                "source":   record.get("source",   "") if isinstance(record, dict) else "",
                "url":      record.get("url",      "") if isinstance(record, dict) else "",
                "category": record.get("category", "") if isinstance(record, dict) else "",
            })

        self._loaded = True
        logger.info(
            "Loaded {} docs from {} ({} blank skipped)", len(self.documents), filepath, skipped
        )

    def get_document(self, idx: int) -> Tuple[str, Dict]:
        return self.documents[idx], self.metadata[idx]

    def __len__(self) -> int:
        return len(self.documents)

    def size(self) -> int:
        """Alias for len(self) — kept for backward compatibility."""
        return len(self)
