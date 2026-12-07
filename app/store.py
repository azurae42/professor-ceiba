"""store.py — ChromaDB persistence and top-k search.

We always pass our own vectors (Google AI embeddings=...) so Chroma never runs its
default embedder. Distance is cosine; score = 1 - distance = cosine similarity.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import chromadb

from . import config
from .chunk import Chunk
from .embed import DIM, MODEL


@dataclass
class Hit:
    id: str
    text: str
    source: str
    title: str
    section: str
    score: float
    metadata: dict


class Store:
    def __init__(self, path: str | Path | None = None, name: str | None = None):
        self.path = Path(path or config.CHROMA_DIR)
        self.path.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(self.path))
        self.col = self.client.get_or_create_collection(
            name or config.COLLECTION,
            metadata={"hnsw:space": "cosine", "embedding_model": MODEL, "dim": DIM},
        )

    def count(self) -> int:
        return self.col.count()

    def existing_ids(self, ids: list[str]) -> set[str]:
        found: set[str] = set()
        for i in range(0, len(ids), 2000):
            found.update(self.col.get(ids=ids[i : i + 2000], include=[])["ids"])
        return found

    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        self.col.upsert(
            ids=[c.id for c in chunks],
            embeddings=embeddings,
            documents=[c.text for c in chunks],
            metadatas=[c.metadata() for c in chunks],
        )

    def query(self, embedding: list[float], k: int = 4, where: dict | None = None) -> list[Hit]:
        if self.count() == 0:
            return []
        res = self.col.query(
            query_embeddings=[embedding],
            n_results=k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        hits = []
        for id_, doc, meta, dist in zip(res["ids"][0], res["documents"][0],
                                        res["metadatas"][0], res["distances"][0]):
            hits.append(Hit(id=id_, text=doc, source=meta.get("source", ""), title=meta.get("title", ""),
                            section=meta.get("section", ""), score=round(1.0 - dist, 4), metadata=meta))
        return hits

    def delete_source(self, source: str) -> None:
        self.col.delete(where={"source": source})

    def titles(self) -> list[str]:
        metas = self.col.get(include=["metadatas"])["metadatas"]
        return sorted({m["title"] for m in metas if m.get("title")})

    def sources(self) -> int:
        metas = self.col.get(include=["metadatas"])["metadatas"]
        return len({m.get("source") for m in metas})
