"""ingest.py — chunk -> embed -> store, resumable and quota-aware.

Used by POST /ingest (API) and by the command line for the bulk load:

    python -m app.ingest data/ --dry-run                 # how many texts / tokens / dollars?
    python -m app.ingest data/ --range 1-151             # only dex 1..151
    python -m app.ingest data/ --max-texts 900           # stop after 900 texts (free plan)

Chunks already in Chroma (same id) are skipped, so an interrupted or paused run simply resumes.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from . import config
from .chunk import Chunk, chunk_file
from .embed import Embedder, QuotaExhausted, EmbeddingError, est_tokens
from .store import Store

PRICE_PER_M_TOKENS = 0.15   # USD, gemini-embedding-001 paid tier


@dataclass
class IngestResult:
    status: str = "done"          # done | paused_daily_quota | budget_reached | error
    files: int = 0
    chunks_total: int = 0
    chunks_added: int = 0
    chunks_skipped: int = 0
    message: str = ""


def collect_chunks(paths: list[Path], dex_range: tuple[int, int] | None = None) -> tuple[list[Chunk], int]:
    files: list[Path] = []
    for p in paths:
        files.extend(sorted(p.glob("*.md")) if p.is_dir() else [p])
    if dex_range:
        files = [f for f in files if f.name[:4].isdigit() and dex_range[0] <= int(f.name[:4]) <= dex_range[1]]
    chunks: list[Chunk] = []
    for f in files:
        chunks.extend(chunk_file(f))
    return chunks, len(files)


def ingest_paths(
    paths: list[Path],
    embedder: Embedder,
    store: Store,
    dex_range: tuple[int, int] | None = None,
    max_texts: int | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> IngestResult:
    chunks, n_files = collect_chunks(paths, dex_range)
    res = IngestResult(files=n_files, chunks_total=len(chunks))
    have = store.existing_ids([c.id for c in chunks])
    pending = [c for c in chunks if c.id not in have]
    res.chunks_skipped = len(chunks) - len(pending)
    if max_texts is not None:
        pending = pending[:max_texts]
        capped = len(chunks) - res.chunks_skipped > max_texts
    else:
        capped = False

    texts = [c.text for c in pending]
    try:
        for idxs in embedder.batches(texts):
            batch = [pending[i] for i in idxs]
            vecs = embedder.embed_batch([texts[i] for i in idxs], "RETRIEVAL_DOCUMENT")
            store.add(batch, vecs)                    # saved right away: safe to interrupt
            res.chunks_added += len(batch)
            if on_progress:
                on_progress(res.chunks_added, len(pending))
    except QuotaExhausted as exc:
        res.status, res.message = "paused_daily_quota", str(exc)[:300]
    except EmbeddingError as exc:
        res.status, res.message = "error", str(exc)[:300]
    else:
        if capped:
            res.status = "budget_reached"
    return res


def _parse_range(s: str | None) -> tuple[int, int] | None:
    if not s:
        return None
    lo, _, hi = s.partition("-")
    return int(lo), int(hi or lo)


def main() -> int:
    ap = argparse.ArgumentParser(description="Bulk-index cleaned articles into ChromaDB.")
    ap.add_argument("paths", nargs="*", type=Path, default=[config.DATA_DIR])
    ap.add_argument("--range", default=None, metavar="A-B", help="only dex numbers A..B")
    ap.add_argument("--max-texts", type=int, default=None, help="stop after N new texts (daily quota)")
    ap.add_argument("--dry-run", action="store_true", help="count work and estimate cost; no API calls")
    args = ap.parse_args()

    dex_range = _parse_range(args.range)
    store = Store()
    chunks, n_files = collect_chunks(args.paths, dex_range)
    have = store.existing_ids([c.id for c in chunks])
    pending = [c for c in chunks if c.id not in have]
    tokens = sum(est_tokens(c.text) for c in pending)
    print(f"{n_files} files, {len(chunks)} chunks; {len(chunks) - len(pending)} already indexed, "
          f"{len(pending)} to embed (~{tokens:,} tokens, ~${tokens / 1e6 * PRICE_PER_M_TOKENS:.2f} on the paid plan)")
    if args.dry_run or not pending:
        return 0

    embedder = Embedder()
    start = time.monotonic()

    def progress(done: int, total: int) -> None:
        rate = done / max(time.monotonic() - start, 1e-6) * 60
        print(f"\r  {done}/{total} embedded  ({rate:.0f}/min)  ", end="", flush=True)

    res = ingest_paths(args.paths, embedder, store, dex_range, args.max_texts, progress)
    print(f"\n{res.status}: +{res.chunks_added} chunks, collection now has {store.count()}"
          + (f"\n  {res.message}" if res.message else ""))
    if res.status == "paused_daily_quota":
        print("  Daily quota reached. Run the same command again after the reset (midnight Pacific).")
    return 0 if res.status in ("done", "budget_reached") else 1


if __name__ == "__main__":
    sys.exit(main())
