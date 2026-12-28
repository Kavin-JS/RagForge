"""Hierarchical summarizer — async-parallel, event-loop safe, configurable."""

import asyncio
import concurrent.futures
from typing import List, Optional

from loguru import logger
from openai import AsyncOpenAI, OpenAI

from .llm import BASE_URL, DEFAULT_MODEL, RETRYABLE, answer_text, request
from .retry import with_retry

_PROMPT = "Summarize this text concisely, preserving key information:\n\n{text}\n\nSummary:"


class HierarchicalSummarizer:
    def __init__(
        self,
        api_key:           str                 = "",
        model:             str                 = DEFAULT_MODEL,
        client:            Optional[OpenAI] = None,
        chunk_max_tokens:  int                 = 200,
        doc_max_tokens:    int                 = 300,
        group_max_tokens:  int                 = 400,
        final_max_tokens:  int                 = 500,
        chunk_size:        int                 = 1000,
        levels:            int                 = 2,
    ) -> None:
        self.sync_client      = client or OpenAI(api_key=api_key, base_url=BASE_URL)
        _key                  = getattr(self.sync_client, "api_key", "") or api_key
        self.async_client     = AsyncOpenAI(api_key=_key, base_url=BASE_URL)
        self.model            = model
        self.chunk_max_tokens = chunk_max_tokens
        self.doc_max_tokens   = doc_max_tokens
        self.group_max_tokens = group_max_tokens
        self.final_max_tokens = final_max_tokens
        self.chunk_size       = chunk_size
        self.levels           = levels

    def chunk_text(self, text: str, chunk_size: Optional[int] = None) -> List[str]:
        size  = chunk_size if chunk_size is not None else self.chunk_size
        words = text.split()
        return [" ".join(words[i: i + size]) for i in range(0, len(words), size)]

    @with_retry(max_attempts=4, base_delay=1.0, retryable=RETRYABLE)
    def summarize_single(self, text: str, max_tokens: int = 200) -> str:
        r = self.sync_client.chat.completions.create(
            **request(self.model, _PROMPT.format(text=text), max_tokens)
        )
        return answer_text(r)

    async def _summarize_async(self, text: str, max_tokens: int) -> str:
        for attempt in range(4):
            try:
                r = await self.async_client.chat.completions.create(
                    **request(self.model, _PROMPT.format(text=text), max_tokens)
                )
                return answer_text(r)
            except RETRYABLE as exc:
                if attempt == 3:
                    raise
                await asyncio.sleep(min(2 ** attempt, 30))
                logger.warning("Async summarise retry {}/4: {}", attempt + 1, exc)
        raise RuntimeError("unreachable")

    async def hierarchical_summarize_async(
        self,
        documents:  List[str],
        chunk_size: Optional[int] = None,
        levels:     Optional[int] = None,
    ) -> str:
        cs  = chunk_size if chunk_size is not None else self.chunk_size
        lvl = levels     if levels     is not None else self.levels
        logger.debug("async summarise | docs={} levels={}", len(documents), lvl)

        all_chunks: List[str] = []
        boundaries: List[int] = [0]
        for doc in documents:
            chunks = self.chunk_text(doc, cs)
            all_chunks.extend(chunks)
            boundaries.append(len(all_chunks))

        chunk_sums = await asyncio.gather(*[
            self._summarize_async(c, self.chunk_max_tokens) for c in all_chunks
        ])
        doc_inputs = [
            "\n".join(chunk_sums[boundaries[i]: boundaries[i + 1]])
            for i in range(len(documents))
        ]
        current = list(await asyncio.gather(*[
            self._summarize_async(d, self.doc_max_tokens) for d in doc_inputs
        ]))
        for _ in range(lvl - 1):
            groups  = self.chunk_text("\n\n".join(current), cs)
            current = list(await asyncio.gather(*[
                self._summarize_async(g, self.group_max_tokens) for g in groups
            ]))
        return await self._summarize_async("\n\n".join(current), self.final_max_tokens)

    async def summarize_if_needed_async(
        self, documents: List[str], max_tokens: int = 8000
    ) -> str:
        combined = "\n\n".join(documents)
        if self.estimate_tokens(combined) > max_tokens:
            logger.info("Summarising {} docs async (~{} tokens)", len(documents),
                        self.estimate_tokens(combined))
            return await self.hierarchical_summarize_async(documents)
        return combined

    def estimate_tokens(self, text: str) -> int:
        return len(text) // 4

    def summarize_if_needed(self, documents: List[str], max_tokens: int = 8000) -> str:
        """Sync wrapper — safe to call from inside a running event loop (FastAPI, Jupyter)."""
        combined = "\n\n".join(documents)
        if self.estimate_tokens(combined) <= max_tokens:
            return combined
        logger.info("Summarising {} docs (~{} tokens > budget {})",
                    len(documents), self.estimate_tokens(combined), max_tokens)
        coro = self.hierarchical_summarize_async(documents)
        try:
            asyncio.get_running_loop()          # raises RuntimeError if no loop
            # Inside a running loop — run in a fresh thread to avoid blocking
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(asyncio.run, coro).result()
        except RuntimeError:
            return asyncio.run(coro)            # no running loop — safe to use directly
