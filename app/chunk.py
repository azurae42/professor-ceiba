"""chunk.py — section-aware chunking of the cleaned WikiDex Markdown files.

Input : one cleaned article (data/0025_pikachu.md): YAML front matter + `#`/`##`/`###` headings.
Output: a list of Chunk objects ready to embed and store in ChromaDB.

Strategy
--------
1. Split the article on its headings into *units* (one per section / sub-section).
2. A unit that fits in `max_words` is one chunk. Tiny neighbouring units (Evolución,
   Debilidades, ...) are merged until they reach `min_words`, so we don't embed 20-word chunks.
3. A unit longer than `max_words` (Pokédex entries, Localización, long Biología) is split
   on line / paragraph boundaries into windows of <= `max_words`; each window repeats the
   last ~`overlap` words (whole lines) of the previous one.
4. Every chunk starts with a context line "<Pokémon> — <Sección > Subsección>" so that it is
   self-contained for the embedder and for the generator (e.g. a bare "Nivel 1: Impactrueno"
   list still says whose moves it is).

No third-party dependencies.

CLI (from rag-app/):
    python -m app.chunk data/                       # stats for every .md in data/
    python -m app.chunk data/0025_pikachu.md --show 5
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

DEFAULT_MAX_WORDS = 300
DEFAULT_OVERLAP = 50
DEFAULT_MIN_WORDS = 80

HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")


@dataclass
class Chunk:
    id: str                 # "0025-003": dex number + position in the article
    text: str               # context line + body: this is what gets embedded and shown
    source: str             # file name, e.g. "0025_pikachu.md"
    title: str              # Pokémon name
    section: str            # "Biología > Formas" (merged units: "Evolución / Otros datos")
    position: int           # chunk index inside the article
    idx: str = ""           # national dex number, 4 digits
    types: str = ""         # "Eléctrico" or "Eléctrico, Dragón"
    url: str = ""
    words: int = 0

    def metadata(self) -> dict:
        """Flat str/int dict, the only kind ChromaDB accepts as metadata."""
        d = asdict(self)
        d.pop("text")
        return d


@dataclass
class _Atom:
    text: str
    sep: str  # separator to put before it when joining ("\n" or "\n\n")


@dataclass
class _Unit:
    path: list[str]                     # [name, "Biología", "Formas"]
    atoms: list[_Atom] = field(default_factory=list)

    @property
    def words(self) -> int:
        return sum(wc(a.text) for a in self.atoms)

    @property
    def title(self) -> str:
        return self.path[-1] if len(self.path) > 1 else "Introducción"

    @property
    def top(self) -> str:
        """Top-level section; the intro paragraph belongs with 'Datos generales'."""
        return self.path[1] if len(self.path) > 1 else "Datos generales"


def wc(s: str) -> int:
    return len(s.split())


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #
def parse_front_matter(md: str) -> tuple[dict, str]:
    if not md.startswith("---\n"):
        return {}, md
    end = md.find("\n---", 4)
    if end == -1:
        return {}, md
    meta = {}
    for line in md[4:end].splitlines():
        key, _, val = line.partition(":")
        val = val.strip()
        try:
            meta[key.strip()] = json.loads(val)   # our cleaner writes JSON-compatible values
        except json.JSONDecodeError:
            meta[key.strip()] = val.strip("'\"")
    return meta, md[end + 4 :].lstrip("\n")


def split_units(body: str, name: str) -> list[_Unit]:
    units: list[_Unit] = []
    stack: dict[int, str] = {}
    cur = _Unit(path=[name])
    blank_before = False
    for line in body.splitlines():
        m = HEADING_RE.match(line)
        if m:
            level, title = len(m.group(1)), m.group(2)
            if level == 1:       # the article title line: already in `name`
                continue
            if cur.atoms:
                units.append(cur)
            stack = {k: v for k, v in stack.items() if k < level}
            stack[level] = title
            cur = _Unit(path=[name] + [stack[k] for k in sorted(stack)])
            blank_before = False
            continue
        if not line.strip():
            blank_before = True
            continue
        cur.atoms.append(_Atom(line.rstrip(), "\n\n" if blank_before else "\n"))
        blank_before = False
    if cur.atoms:
        units.append(cur)
    return units


# --------------------------------------------------------------------------- #
# Splitting
# --------------------------------------------------------------------------- #
def _split_long_atom(a: _Atom, max_words: int) -> list[_Atom]:
    """A single line longer than max_words: cut it on sentences, then on words."""
    if wc(a.text) <= max_words:
        return [a]
    pieces, cur, cw = [], [], 0
    sentences = re.split(r"(?<=[.!?])\s+", a.text)
    for s in sentences:
        words = s.split()
        while len(words) > max_words:              # a monster sentence
            if cur:
                pieces.append(" ".join(cur)); cur, cw = [], 0
            pieces.append(" ".join(words[:max_words]))
            words = words[max_words:]
        if cw + len(words) > max_words and cur:
            pieces.append(" ".join(cur)); cur, cw = [], 0
        cur.append(" ".join(words)); cw += len(words)
    if cur:
        pieces.append(" ".join(cur))
    return [_Atom(p, a.sep if i == 0 else "\n") for i, p in enumerate(pieces)]


def _windows(atoms: list[_Atom], max_words: int, overlap: int) -> list[list[_Atom]]:
    flat: list[_Atom] = []
    for a in atoms:
        flat.extend(_split_long_atom(a, max_words))

    windows: list[list[_Atom]] = []
    cur: list[_Atom] = []
    cw = 0
    for a in flat:
        w = wc(a.text)
        if cur and cw + w > max_words:
            windows.append(cur)
            carry, t = [], 0
            for b in reversed(cur):                # carry whole trailing lines up to `overlap`
                bw = wc(b.text)
                if t + bw > overlap:
                    break
                carry.insert(0, b); t += bw
            cur, cw = carry, t
        cur.append(a); cw += w
    if cur:
        windows.append(cur)
    return windows


def _join(atoms: list[_Atom]) -> str:
    out = ""
    for i, a in enumerate(atoms):
        out += (a.sep if i else "") + a.text
    return out


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def chunk_markdown(
    md: str,
    source: str,
    max_words: int = DEFAULT_MAX_WORDS,
    overlap: int = DEFAULT_OVERLAP,
    min_words: int = DEFAULT_MIN_WORDS,
) -> list[Chunk]:
    meta, body = parse_front_matter(md)
    name = meta.get("name") or _title_from_body(body) or Path(source).stem
    idx = str(meta.get("idx") or re.sub(r"[^a-z0-9]+", "-", Path(source).stem.lower()).strip("-")[:40] or "doc")
    types = ", ".join(meta["types"]) if isinstance(meta.get("types"), list) else str(meta.get("types", ""))
    url = str(meta.get("url", ""))

    units = split_units(body, name)

    # (section label, body text) pairs, before numbering
    parts: list[tuple[str, str]] = []
    group: list[_Unit] = []

    def flush() -> None:
        if not group:
            return
        label = _label(group[0])
        extra = [u.title for u in group[1:]]
        if extra:
            label += " (+ " + ", ".join(t[:40] for t in extra[:3]) + ")"
        text = _join(group[0].atoms)
        for u in group[1:]:
            text += f"\n\n{u.title}:\n" + _join(u.atoms)
        parts.append((label, text))
        group.clear()

    for u in units:
        if u.words > max_words:
            flush()
            for win in _windows(u.atoms, max_words, overlap):
                parts.append((_label(u), _join(win)))
            continue
        gw = sum(x.words for x in group)
        if group and gw < min_words and gw + u.words <= max_words and u.top == group[0].top:
            group.append(u)
        else:
            flush()
            group.append(u)
    flush()

    chunks = []
    for pos, (label, text) in enumerate(parts):
        full = f"{name} — {label}\n{text}"
        chunks.append(
            Chunk(id=f"{idx}-{pos:03d}", text=full, source=source, title=name, section=label,
                  position=pos, idx=idx, types=types, url=url, words=wc(full))
        )
    return chunks


def _label(u: _Unit) -> str:
    return " > ".join(u.path[1:]) if len(u.path) > 1 else "Introducción"


def _title_from_body(body: str) -> str:
    for line in body.splitlines():
        m = HEADING_RE.match(line)
        if m and len(m.group(1)) == 1:
            return m.group(2)
    return ""


def chunk_file(path: str | Path, **kw) -> list[Chunk]:
    p = Path(path)
    return chunk_markdown(p.read_text(encoding="utf-8"), p.name, **kw)


def chunk_dir(directory: str | Path, **kw) -> list[Chunk]:
    out: list[Chunk] = []
    for p in sorted(Path(directory).glob("*.md")):
        out.extend(chunk_file(p, **kw))
    return out


# --------------------------------------------------------------------------- #
# CLI: inspect chunking without touching the API
# --------------------------------------------------------------------------- #
GENERATIONS = [(1, 151), (152, 251), (252, 386), (387, 493), (494, 649),
               (650, 721), (722, 809), (810, 905), (906, 1025)]


def _by_generation(chunks: list[Chunk], daily: int) -> None:
    print(f"\n gen  dex range    files  chunks  cumulative  days@{daily}/day")
    total = 0
    for g, (lo, hi) in enumerate(GENERATIONS, 1):
        cs = [c for c in chunks if c.idx.isdigit() and lo <= int(c.idx) <= hi]
        if not cs:
            continue
        total += len(cs)
        print(f"  {g}   {lo:>4}-{hi:<4}  {len({c.source for c in cs}):>6}  {len(cs):>6}  {total:>10}  {total / daily:>6.1f}")


def _main() -> int:
    ap = argparse.ArgumentParser(description="Inspect how cleaned articles get chunked.")
    ap.add_argument("path", type=Path, help="a .md file or a directory of them")
    ap.add_argument("--max-words", type=int, default=DEFAULT_MAX_WORDS)
    ap.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)
    ap.add_argument("--min-words", type=int, default=DEFAULT_MIN_WORDS)
    ap.add_argument("--show", type=int, default=0, help="print the first N chunks in full")
    ap.add_argument("--range", default=None, metavar="A-B", help="only dex numbers A..B, e.g. 1-151")
    ap.add_argument("--by-gen", action="store_true", help="chunk counts per generation + days of quota")
    ap.add_argument("--daily", type=int, default=900, help="embedding texts you can send per day (default 900)")
    args = ap.parse_args()

    kw = dict(max_words=args.max_words, overlap=args.overlap, min_words=args.min_words)
    chunks = chunk_dir(args.path, **kw) if args.path.is_dir() else chunk_file(args.path, **kw)
    if args.range:
        lo, _, hi = args.range.partition("-")
        chunks = [c for c in chunks if c.idx.isdigit() and int(lo) <= int(c.idx) <= int(hi or lo)]
    if not chunks:
        print("no chunks produced", file=sys.stderr)
        return 1

    sizes = sorted(c.words for c in chunks)
    docs = len({c.source for c in chunks})
    print(f"{len(chunks)} chunks from {docs} file(s)  "
          f"(max_words={args.max_words}, overlap={args.overlap}, min_words={args.min_words})")
    print(f"words/chunk: min {sizes[0]}, median {int(statistics.median(sizes))}, "
          f"p90 {sizes[int(len(sizes) * 0.9) - 1]}, max {sizes[-1]}")
    print(f"total words: {sum(sizes):,}")
    small = sum(1 for s in sizes if s < args.min_words // 2)
    if small:
        print(f"{small} chunk(s) under {args.min_words // 2} words")
    if args.by_gen:
        _by_generation(chunks, args.daily)
    for c in chunks[: args.show]:
        print(f"\n--- {c.id} | {c.section} | {c.words} words ---\n{c.text}")
    return 0


if __name__ == "__main__":
    sys.exit(_main())
