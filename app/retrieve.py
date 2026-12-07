"""retrieve.py — top-k retrieval: pure vector search plus a name-aware boost.

Plain k-NN on a corpus of 1025 near-identical articles can pull "Weedle's biology" for a
question about Pikachu. So: if the question mentions Pokémon by name, we ALSO ask Chroma for
the nearest chunks restricted to those Pokémon (metadata filter `title`), and put those first.
It is still k-NN over Google AI embeddings; the filter only narrows the candidate set.
"""

from __future__ import annotations

import math
import re
import unicodedata

from . import config
from .embed import Embedder
from .store import Hit, Store


def norm_text(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


class NameIndex:
    def __init__(self, titles: list[str]):
        self.names = {}
        for t in titles:
            n = norm_text(t)
            if len(n) >= 3:
                self.names[n] = t

    def find(self, question: str, limit: int = 3) -> list[str]:
        q = f" {norm_text(question)} "
        found = [(n, t) for n, t in self.names.items() if f" {n} " in q]
        found.sort(key=lambda x: -len(x[0]))       # longest match first
        out = []
        for n, t in found:
            if not any(n in norm_text(o) for o in out):   # drop names contained in a longer match
                out.append(t)
        return out[:limit]


class Retriever:
    def __init__(self, store: Store, embedder: Embedder):
        self.store, self.embedder = store, embedder
        self.names = NameIndex(store.titles())

    def refresh_names(self) -> None:
        self.names = NameIndex(self.store.titles())

    def retrieve(self, question: str, k: int | None = None, source: str | None = None) -> list[Hit]:
        k = k or config.TOP_K
        qv = self.embedder.embed_query(question)
        src = {"source": source} if source else None
        global_hits = self.store.query(qv, k, src)

        priority: list[Hit] = []
        names = self.names.find(question)
        if names:
            per = max(2, math.ceil(k * 0.6 / len(names)))
            for n in names:
                where = {"title": n} if not source else {"$and": [{"title": n}, {"source": source}]}
                priority += self.store.query(qv, per, where)

        out, seen = [], set()
        for h in priority + global_hits:
            if h.id not in seen:
                seen.add(h.id)
                out.append(h)
            if len(out) >= k:
                break
        out.sort(key=lambda h: -h.score)
        return out
