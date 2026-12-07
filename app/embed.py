"""embed.py — the single Google AI embeddings client (gemini-embedding-001).

* The SAME model embeds documents and questions; only the task type differs
  (RETRIEVAL_DOCUMENT vs RETRIEVAL_QUERY).
* Vectors are cut to DIM=768 dimensions and L2-normalised here (the API only
  normalises the full 3072-dim output).
* Free-plan quotas count every TEXT in a batch as one request, so the limiter
  below counts texts per minute and (estimated) tokens per minute.
* A 429 about the DAILY quota raises QuotaExhausted instead of retrying forever.
"""

from __future__ import annotations

import math
import re
import time
from collections import deque

from google import genai
from google.genai import errors, types

from . import config

MODEL = "gemini-embedding-001"
DIM = 768
MAX_RETRIES = 6
BATCH_MAX_TOKENS = 12_000      # API limit is 20k tokens per request
BATCH_MAX_TEXTS = 100          # API limit is 250 texts per request


class QuotaExhausted(RuntimeError):
    """The daily embedding quota is used up; try again after the reset."""


class EmbeddingError(RuntimeError):
    pass


def est_tokens(text: str) -> int:
    """Rough token estimate for Spanish text (measured ~1.9 tokens/word on this corpus)."""
    return int(len(text.split()) * 2) + 8


def make_batches(texts: list[str], max_texts: int = BATCH_MAX_TEXTS,
                 max_tokens: int = BATCH_MAX_TOKENS) -> list[list[int]]:
    """Group text indices into batches bounded by count and estimated tokens."""
    batches, cur, tok = [], [], 0
    for i, t in enumerate(texts):
        n = est_tokens(t)
        if cur and (len(cur) >= max_texts or tok + n > max_tokens):
            batches.append(cur)
            cur, tok = [], 0
        cur.append(i)
        tok += n
    if cur:
        batches.append(cur)
    return batches


def _normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


def _is_daily_quota(message: str) -> bool:
    return bool(re.search(r"per ?day|daily", message, re.IGNORECASE))


class _Limiter:
    """Sliding 60-second window over texts and estimated tokens."""

    def __init__(self, rpm: int, tpm: int):
        self.rpm, self.tpm = rpm, tpm
        self.events: deque[tuple[float, int, int]] = deque()

    def wait(self, n_texts: int, tokens: int) -> None:
        while True:
            now = time.monotonic()
            while self.events and now - self.events[0][0] >= 60:
                self.events.popleft()
            used_n = sum(e[1] for e in self.events)
            used_t = sum(e[2] for e in self.events)
            if not self.events or (used_n + n_texts <= self.rpm and used_t + tokens <= self.tpm):
                break
            time.sleep(max(60 - (now - self.events[0][0]) + 0.05, 0.1))
        self.events.append((time.monotonic(), n_texts, tokens))


class Embedder:
    def __init__(self, api_key: str | None = None, rpm: int | None = None, tpm: int | None = None):
        key = api_key or config.GOOGLE_API_KEY
        if not key:
            raise EmbeddingError("GOOGLE_API_KEY is missing (put it in .env)")
        self.client = genai.Client(api_key=key)
        self.limiter = _Limiter(rpm or config.EMBED_RPM, tpm or config.EMBED_TPM)
        self.max_texts = min(BATCH_MAX_TEXTS, self.limiter.rpm)
        self.max_tokens = min(BATCH_MAX_TOKENS, self.limiter.tpm // 2)

    def batches(self, texts: list[str]) -> list[list[int]]:
        return make_batches(texts, self.max_texts, self.max_tokens)

    def embed_batch(self, texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
        """ONE API call. The caller keeps the batch within self.max_texts / self.max_tokens."""
        delay = 10.0
        for attempt in range(MAX_RETRIES):
            self.limiter.wait(len(texts), sum(est_tokens(t) for t in texts))
            try:
                resp = self.client.models.embed_content(
                    model=MODEL,
                    contents=texts,
                    config=types.EmbedContentConfig(task_type=task_type, output_dimensionality=DIM),
                )
                return [_normalize(list(e.values)) for e in resp.embeddings]
            except errors.APIError as exc:
                code, msg = getattr(exc, "code", None), str(exc)
                if code == 429:
                    if _is_daily_quota(msg):
                        raise QuotaExhausted(msg) from exc
                elif code is not None and code < 500:
                    raise EmbeddingError(f"HTTP {code}: {msg}") from exc
                time.sleep(delay)
                delay = min(delay * 2, 90)
            except Exception as exc:                      # network hiccup
                if attempt >= 2:
                    raise EmbeddingError(f"{type(exc).__name__}: {exc}") from exc
                time.sleep(delay)
        raise EmbeddingError("gave up after repeated rate-limit / server errors")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = [[] for _ in texts]
        for idxs in self.batches(texts):
            vecs = self.embed_batch([texts[i] for i in idxs], "RETRIEVAL_DOCUMENT")
            for i, v in zip(idxs, vecs):
                out[i] = v
        return out

    def embed_query(self, question: str) -> list[float]:
        return self.embed_batch([question], "RETRIEVAL_QUERY")[0]
