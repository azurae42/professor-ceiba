#!/usr/bin/env python3
"""clean-pokedex.py — turn the raw WikiDex HTML in cache/ into clean Markdown in data/.

Layout (all relative to the project root, same as fetch-pokedex.py):
    cache/<idx>_<name>.html   raw articles (input)
    cache/pokedex.csv         idx,name,url (used for the `url` field; optional)
    data/<idx>_<name>.md      one cleaned article per Pokémon (output), e.g. 0025_pikachu.md

Each output file is:
    YAML front matter (idx, name, url, source, types, generation, category)
    # Name
    intro paragraph(s)
    ## Datos generales      (type, abilities, height, weight, egg groups, ...)
    ## <sections>           (Etimología, Biología, Evolución, Descripción Pokédex, ...)

What is kept: intro, etymology, biology (incl. forms), evolution, main-series data,
Pokédex entries, locations, moves (latest game only), base stats, weaknesses, trivia.
What is dropped: anime/manga/TCG appearances, sprites/icons/3D/gallery, spin-off data,
events, other languages, references, navboxes, images and all page chrome.
Tune the SKIP / KEEP sets below if you want a different scope.

Re-running overwrites the output (cleaning is cheap), so just run it again after tweaks.

Usage:
    python -m scripts.clean_pokedex.py                  # everything in cache/
    python -m scripts.clean_pokedex.py --limit 10       # first 10 files only (test run)
    python -m scripts.clean_pokedex.py --only 25 133    # specific dex numbers
    python -m scripts.clean_pokedex.py --jobs 1         # no multiprocessing (easier to debug)

Dependencies:  pip install beautifulsoup4 lxml
"""

import argparse
import csv
import json
import os
import re
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from bs4 import BeautifulSoup, NavigableString, Tag

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "cache"
DATA_DIR = ROOT / "data"
INDEX_CSV = CACHE_DIR / "pokedex.csv"

# --------------------------------------------------------------------------- #
# Scope: which sections to keep (all lowercase)
# --------------------------------------------------------------------------- #
KEEP_H2 = {
    "etimología", "biología", "evolución", "otros datos", "descripción pokédex",
    "localización", "movimientos", "características de combate",
    "debilidades y resistencias", "curiosidades",
    "historia", "diferencia de sexo"
}
SKIP_H2 = {
    "iconos", "sprites", "capturas del modelo 3d", "grito", "otras apariciones",
    "imágenes", "galería", "en otros idiomas", "anotaciones", "véase también",
    "referencias", "notas", "enlaces externos", "en el pokémon center mega tokyo",
    "vídeos"
}
# Sub-sections (h3) that are never kept under these h2s (spin-offs, anime, events...).
H3_SKIP_ALL_UNDER = {"descripción pokédex", "localización", "otros datos"}
# Under "Movimientos" only these h3s are kept (prefix match): level-up, TM/HM, egg moves.
MOVES_H3_KEEP = ("subiendo", "mt", "dt", "movimientos de huevo")
# h3 titles (prefix match) that are spin-off/anime material wherever they appear.
SPINOFF_H3 = ("en otros videojuegos", "otros videojuegos", "en el anime", "en el manga")
# In these sections, "intro:" lines such as "Estas son las entradas sobre X:" are noise.
COLON_DROP_UNDER = {
    "descripción pokédex", "localización", "movimientos", "características de combate",
    "debilidades y resistencias", "otros datos",
}

TYPES = {
    "Acero", "Agua", "Bicho", "Dragón", "Eléctrico", "Fantasma", "Fuego", "Hada",
    "Hielo", "Lucha", "Normal", "Planta", "Psíquico", "Roca", "Siniestro",
    "Tierra", "Veneno", "Volador", "Estelar",
}
STAT_NAMES = ["PS", "Ataque", "Defensa", "At. Esp.", "Def. Esp.", "Velocidad"]
KEEP_ALT = {"Macho", "Hembra"}


# --------------------------------------------------------------------------- #
# Text helpers
# --------------------------------------------------------------------------- #
def norm(s: str) -> str:
    """Collapse whitespace and fix the spacing HTML leaves around punctuation."""
    s = s.replace("\xa0", " ").replace("\u200b", "")
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"\s+([,.;:!?)\]»])", r"\1", s)
    s = re.sub(r"([(\[«¿¡])\s+", r"\1", s)
    return s


def text_of(node: Tag, sep: str = "") -> str:
    return norm(node.get_text(sep))


def prune(root: Tag) -> None:
    """Remove page chrome and turn the few images we care about into text."""
    for t in root.find_all(["style", "script", "link", "noscript", "figure"]):
        t.extract()
    for t in root.select("sup, .mw-editsection, .noprint, .mw-empty-elt"):
        t.extract()
    for br in root.find_all("br"):
        br.replace_with(NavigableString(" "))
    for img in root.find_all("img"):
        alt = (img.get("alt") or "").strip()
        if alt.startswith("Tipo "):
            rep = f" {alt[5:]} "          # type icon -> "Eléctrico"
        elif alt in KEEP_ALT:
            rep = f" {alt} "              # gender icon
        else:
            rep = ""
        img.replace_with(NavigableString(rep))


def heading_text(h: Tag) -> str:
    t = text_of(h)
    return re.sub(r"\s*\[\s*editar.*?\]\s*$", "", t).strip()


def types_in(cell: Tag) -> list[str]:
    return [w for w in text_of(cell).split() if w in TYPES]


def strip_trailing_slashes(s: str) -> str:
    return re.sub(r"(\s*/)+\s*$", "", s).strip()


# --------------------------------------------------------------------------- #
# Block renderers
# --------------------------------------------------------------------------- #
def render_list(lst: Tag, depth: int = 0) -> list[str]:
    lines = []
    for li in lst.find_all("li", recursive=False):
        own, nested = [], []
        for ch in li.children:
            if isinstance(ch, Tag) and ch.name in ("ul", "ol", "dl"):
                nested.append(ch)
            elif isinstance(ch, Tag):
                own.append(ch.get_text(""))
            else:
                own.append(str(ch))
        t = norm("".join(own))
        # game-code lists like "(5% R/Z/E/D/P)" are noise
        t = re.sub(r"\((\d+(?:[.,]\d+)?%)\s+(?:[A-Za-zΩα]{1,3}\s*/\s*)+[A-Za-zΩα]{1,3}\)", r"(\1)", t)
        if t and (nested or not t.endswith(":")):
            lines.append("  " * depth + "- " + t)
        for n in nested:
            lines.extend(render_list(n, depth + 1))
    return lines


def render_dl(dl: Tag) -> list[str]:
    lines = []
    for ch in dl.children:
        if not isinstance(ch, Tag):
            continue
        t = text_of(ch)
        if not t:
            continue
        lines.append(f"**{t}**" if ch.name == "dt" else t)
    return lines


def edition_label(th: Tag) -> str:
    names = []
    for a in th.find_all("a"):
        t = text_of(a)
        if t and t not in names:
            names.append(t)
    return " / ".join(names) if names else text_of(th)


def render_entries(table: Tag) -> list[str]:
    """Pokédex-entry / location tables: [Gen | Icono | Edición | Texto] -> grouped lines.

    Editions that share an identical text (or share one rowspan'd cell) are merged:
        - Rojo / Azul: Cuando varios de estos Pokémon se juntan...
    """
    entries: list[tuple[list[str], str]] = []
    cur = None
    remaining = 0
    for tr in table.find_all("tr"):
        tds = tr.find_all("td", recursive=False)
        ths = tr.find_all("th", recursive=False)
        ed = edition_label(ths[-1]) if ths else ""
        if not tds:
            if cur is not None and remaining > 0 and ed:
                cur[0].append(ed)
                remaining -= 1
            continue
        desc = text_of(tds[-1])
        halves = [h.strip() for h in desc.split("/")]
        if len(halves) == 2 and halves[0] and halves[0] == halves[1]:
            desc = halves[0]  # same text listed twice (e.g. ES / LA wording)
        try:
            remaining = int(tds[-1].get("rowspan", 1)) - 1
        except ValueError:
            remaining = 0
        if not desc:
            cur = None
            continue
        cur = ([ed] if ed else [], desc)
        entries.append(cur)

    grouped: dict[str, list[str]] = {}
    for eds, desc in entries:
        bucket = grouped.setdefault(desc, [])
        for e in eds:
            if e not in bucket:
                bucket.append(e)
    return [
        f"- {' / '.join(eds) + ': ' if eds else ''}{desc}"
        for desc, eds in grouped.items()
        if not (len(desc) < 90 and re.search(r"\bno aparece\b", desc))
    ]


def render_stats(table: Tag, name: str) -> list[str]:
    base, evs, total = [], [], None
    for tr in table.find_all("tr"):
        cells = [text_of(c) for c in tr.find_all(["th", "td"], recursive=False)]
        if len(cells) < 3:
            continue
        if cells[0] in STAT_NAMES and cells[1].isdigit():
            base.append(f"{cells[0]} {cells[1]}")
            if cells[-1].isdigit() and int(cells[-1]) > 0:
                evs.append(f"{cells[0]} {cells[-1]}")
        elif cells[0] == "Total" and cells[1].isdigit():
            total = cells[1]
    if not base:
        return []
    out = [f"Estadísticas base de {name}: " + ", ".join(base) + (f" (total {total})." if total else ".")]
    if evs:
        out.append(f"Puntos de esfuerzo (EVs) que otorga {name} al ser derrotado: " + ", ".join(evs) + ".")
    return out


def render_weakness(table: Tag, name: str) -> list[str]:
    lines = []
    for tr in table.find_all("tr"):
        tds = tr.find_all("td", recursive=False)
        if len(tds) == 3:
            label = text_of(tds[1]).rstrip(":").strip()
            tps = types_in(tds[2])
            if tps and label != "Daño normal":
                lines.append(f"- {label}: {', '.join(tps)}")
        elif len(tds) == 1:
            t = text_of(tds[0])
            if len(t) > 20 and not t.startswith("Estas debilidades"):
                lines.append(t)
    if not lines:
        return []
    return [f"Debilidades y resistencias de {name}:"] + lines


def table_rows(table: Tag) -> tuple[list[str], list[list[str]]]:
    header, rows = None, []
    for tr in table.find_all("tr"):
        ths = [text_of(x) for x in tr.find_all("th", recursive=False)]
        tds = tr.find_all("td", recursive=False)
        if ths and not tds and header is None:
            header = ths
            continue
        if tds:
            rows.append([strip_trailing_slashes(text_of(td)) for td in tds])
    return header or [], rows


def col(header: list[str], prefix: str) -> int | None:
    for i, h in enumerate(header):
        if h.lower().startswith(prefix.lower()):
            return i
    return None


def render_moves(table: Tag, panel_title: str | None) -> list[str]:
    header, rows = table_rows(table)
    mi = col(header, "Movimiento")
    if mi is None or not rows:
        return []
    # re-pad rows that lost leading cells to a rowspan
    fixed, prev = [], None
    for r in rows:
        if len(r) < len(header) and prev:
            r = prev[: len(header) - len(r)] + r
        fixed.append(r)
        prev = r
    rows = fixed

    lines = [f"Según {panel_title}:"] if panel_title else []
    li = col(header, "Nivel")
    if li is not None:
        levels: dict[str, list[str]] = {}
        for r in rows:
            if mi < len(r) and li < len(r) and r[mi]:
                levels.setdefault(r[li], []).append(r[mi])
        for lv, mvs in levels.items():
            label = f"Nivel {lv}" if lv.isdigit() else lv
            lines.append(f"- {label}: {', '.join(mvs)}")
    elif header and header[0].upper().startswith(("MT", "DT", "MO")):
        items = []
        for r in rows:
            if mi < len(r) and r[mi]:
                code = r[0] if r[0] != r[mi] else ""
                items.append(f"{code} {r[mi]}".strip())
        if items:
            lines.append(", ".join(items))
    else:  # egg moves and anything else: just names
        names = []
        for r in rows:
            if mi < len(r) and r[mi] and r[mi] not in names:
                names.append(r[mi])
        if names:
            lines.append(", ".join(names))
    return lines if len(lines) > (1 if panel_title else 0) else []


def render_tabber(tab: Tag) -> list[str]:
    """Moves are shown per game in tabs; keep only the first (most recent) game."""
    panel = tab.select_one("article.tabber__panel")
    title = panel.get("title") if panel else None
    table = (panel or tab).find("table")
    return render_moves(table, title) if table else []


def render_otros_datos(div: Tag) -> list[str]:
    for h3 in div.find_all("h3"):
        if "Videojuegos principales" in text_of(h3):
            ul = h3.find_next_sibling("ul")
            if ul:
                return render_list(ul)
    return []


# --------------------------------------------------------------------------- #
# Infobox
# --------------------------------------------------------------------------- #
def parse_infobox(box: Tag) -> dict:
    d: dict = {}
    t = box.select_one(".titulo")
    d["name"] = text_of(t) if t else ""
    jp = box.select_one(".nombrejapones")
    d["jp"] = text_of(jp) if jp else ""
    num = box.select_one("#numeronacional")
    d["number"] = int(text_of(num)) if num and text_of(num).isdigit() else None

    rows: dict[str, Tag] = {}
    for tr in box.select("table.datos tr"):
        th, td = tr.find("th"), tr.find("td")
        if th and td:
            rows[text_of(th)] = td

    def links(td: Tag) -> str:
        names = []
        for a in td.find_all("a"):
            t = text_of(a)
            if t and t not in names:
                names.append(t)
        return " / ".join(names) if names else text_of(td)

    for label, td in rows.items():
        l = label.lower()
        if l.startswith("tipo"):
            d["types"] = list(dict.fromkeys(types_in(td)))
        elif l.startswith("generaci"):
            d["generation"] = text_of(td)
        elif l.startswith("categor"):
            d["category"] = text_of(td)
        elif l.startswith("hab. oculta"):
            d["hidden"] = links(td)
        elif l.startswith("habilidad"):
            d["abilities"] = links(td)
        elif l.startswith("peso"):
            d["weight"] = text_of(td)
        elif l.startswith("altura"):
            d["height"] = text_of(td)
        elif l.startswith("grupo"):
            d["egg"] = links(td)
        elif l.startswith("sexo"):
            d["sex"] = text_of(td)
        elif l.startswith("color"):
            d["color"] = re.sub(r"\s*[^\wáéíóúñü ]+$", "", text_of(td)).strip()
    return d


def render_general(d: dict) -> list[str]:
    name = d["name"]
    out = [f"- Nombre: {name}"]
    if d.get("jp"):
        out.append(f"- Nombre japonés: {d['jp']}")
    if d.get("number"):
        out.append(f"- Número en la Pokédex Nacional: {d['number']}")
    for key, label in [
        ("generation", "Generación en que apareció"), ("category", "Categoría"),
    ]:
        if d.get(key):
            out.append(f"- {label}: {d[key]}")
    if d.get("types"):
        out.append(f"- Tipo{'s' if len(d['types']) > 1 else ''}: {' / '.join(d['types'])}")
    if d.get("abilities"):
        out.append(f"- Habilidades: {d['abilities']}")
    if d.get("hidden"):
        out.append(f"- Habilidad oculta: {d['hidden']}")
    for key, label in [
        ("weight", "Peso"), ("height", "Altura"), ("egg", "Grupos de huevo"),
        ("sex", "Proporción de sexos"), ("color", "Color en la Pokédex"),
    ]:
        if d.get(key):
            out.append(f"- {label}: {d[key]}")
    return out


# --------------------------------------------------------------------------- #
# Article -> Markdown
# --------------------------------------------------------------------------- #
class CleanError(Exception):
    pass


def h3_skipped(h2: str, h3: str) -> bool:
    if not h3:
        return False
    if h3.startswith(SPINOFF_H3):
        return True
    if h2 in H3_SKIP_ALL_UNDER:
        return True
    if h2 == "movimientos":
        return not h3.startswith(MOVES_H3_KEEP)
    return False


def render_items(items: list) -> list[str]:
    """Drop headings that end up with no content below them."""
    out, n = [], len(items)
    for i, it in enumerate(items):
        if it[0] == "h":
            lvl = it[1]
            has = False
            for j in range(i + 1, n):
                if items[j][0] == "h" and items[j][1] <= lvl:
                    break
                if items[j][0] == "b":
                    has = True
                    break
            if has:
                out.append(f"{'#' * lvl} {it[2]}")
        else:
            out.append(it[1])
    return out


def convert(html: str, idx: str, fallback_name: str, url: str) -> tuple[str, dict]:
    soup = BeautifulSoup(html, "lxml")
    root = soup.select_one("#mw-content-text .mw-parser-output")
    if root is None:
        raise CleanError("article body not found (#mw-content-text .mw-parser-output)")
    if not url:
        canon = soup.find("link", rel="canonical")
        url = canon["href"] if canon and canon.get("href") else ""

    prune(root)
    box = root.select_one("div.cuadro_pokemon")
    info = parse_infobox(box) if box else {}
    name = info.get("name") or fallback_name
    info["name"] = name

    items: list = []
    h2 = h3 = h3_title = last_label = ""
    skip = False
    stats_seen = False
    stats = {"unknown_h2": [], "pokedex_entries": 0}

    def add(text: str) -> None:
        if text:
            items.append(("b", text))

    for el in root.children:
        if not isinstance(el, Tag):
            continue
        if el.name in ("h2", "h3", "h4"):
            title = heading_text(el)
            lvl = int(el.name[1])
            if lvl == 2:
                h2, h3, h3_title, stats_seen = title.lower(), "", "", False
                last_label = ""
                if h2 not in KEEP_H2 and h2 not in SKIP_H2:
                    stats["unknown_h2"].append(title)
            elif lvl == 3:
                h3, h3_title, stats_seen = title.lower(), title, False
            skip = h2 in SKIP_H2 or h3_skipped(h2, h3)
            if not skip:
                items.append(("h", lvl, title))
            continue
        if skip:
            continue

        cls = set(el.get("class") or [])
        if el.name == "p":
            t = text_of(el)
            if t and not (t.endswith(":") and h2 in COLON_DROP_UNDER):
                add(t)
        elif el.name in ("ul", "ol"):
            if not ({"gallery", "mw-gallery-nolines"} & cls):
                add("\n".join(render_list(el)))
        elif el.name == "dl":
            if h2 == "debilidades y resistencias":
                last_label = " ".join(render_dl(el)).replace("**", "")  # names the next table
            else:
                add("\n".join(render_dl(el)))
        elif el.name == "table":
            if "pokedex" in cls or "localizacion" in cls:
                lines = render_entries(el)
                if "pokedex" in cls:
                    stats["pokedex_entries"] += len(lines)
                add("\n".join(lines))
            elif "caracteristicas" in cls:
                if not stats_seen:
                    lines = render_stats(el, h3_title or name)
                    if lines:
                        stats_seen = True
                        add("\n".join(lines))
            elif h2 == "debilidades y resistencias":
                add("\n".join(render_weakness(el, last_label or name)))
                last_label = ""
            elif h2 == "movimientos":
                add("\n".join(render_moves(el, None)))
        elif el.name == "div":
            if "tabber" in cls and h2 == "movimientos":
                add("\n".join(render_tabber(el)))
            elif "widthotrosdatos" in cls and h2 == "otros datos":
                add("\n".join(render_otros_datos(el)))

    # intro = blocks before the first heading
    k = 0
    while k < len(items) and items[k][0] == "b":
        k += 1
    intro, rest = items[:k], items[k:]

    front = ["---", f"idx: {json.dumps(idx)}", f"name: {json.dumps(name, ensure_ascii=False)}",
             f"url: {json.dumps(url)}", 'source: "WikiDex"']
    if info.get("types"):
        front.append(f"types: {json.dumps(info['types'], ensure_ascii=False)}")
    for key in ("generation", "category"):
        if info.get(key):
            front.append(f"{key}: {json.dumps(info[key], ensure_ascii=False)}")
    front.append("---")

    parts = ["\n".join(front), f"# {name}"]
    parts += [it[1] for it in intro]
    parts += ["## Datos generales\n\n" + "\n".join(render_general(info))]
    parts += render_items(rest)
    md = "\n\n".join(parts)
    md = re.sub(r"\n{3,}", "\n\n", md).strip() + "\n"
    return md, {"info": info, **stats}


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def load_urls() -> dict[str, str]:
    if not INDEX_CSV.exists():
        return {}
    with INDEX_CSV.open(encoding="utf-8", newline="") as f:
        return {r["idx"]: r["url"] for r in csv.DictReader(f)}


def process(job: tuple) -> dict:
    src, dst, idx, url = job
    res = {"file": dst.name, "ok": False, "bytes": 0, "warnings": [], "unknown_h2": [], "error": None}
    try:
        html = Path(src).read_text(encoding="utf-8")
        fallback = Path(src).stem.split("_", 1)[-1].replace("-", " ").title()
        md, meta = convert(html, idx, fallback, url)
        tmp = Path(dst).with_suffix(".md.part")
        tmp.write_text(md, encoding="utf-8")
        tmp.replace(dst)
        res.update(ok=True, bytes=len(md.encode("utf-8")), unknown_h2=meta["unknown_h2"])
        if not meta["info"].get("types"):
            res["warnings"].append("no types parsed")
        if meta["pokedex_entries"] == 0:
            res["warnings"].append("no Pokédex entries")
        if len(md) < 1500:
            res["warnings"].append(f"very short output ({len(md)} chars)")
    except Exception as exc:  # keep going; report at the end
        res["error"] = f"{type(exc).__name__}: {exc}"
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description="Clean cached WikiDex HTML into Markdown.")
    ap.add_argument("--limit", type=int, default=None, help="process at most N files (for testing)")
    ap.add_argument("--only", nargs="+", default=None, help="dex numbers to process, e.g. --only 25 133")
    ap.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1), help="parallel workers (1 = off)")
    ap.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    ap.add_argument("--out-dir", type=Path, default=DATA_DIR)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(args.cache_dir.glob("[0-9][0-9][0-9][0-9]_*.html"))
    if args.only:
        wanted = {f"{int(x):04d}" for x in args.only}
        files = [f for f in files if f.name[:4] in wanted]
    if args.limit is not None:
        files = files[: args.limit]
    if not files:
        print(f"No HTML files found in {args.cache_dir}", file=sys.stderr)
        return 1

    urls = load_urls()
    jobs = [(str(f), args.out_dir / (f.stem + ".md"), f.name[:4], urls.get(f.name[:4], "")) for f in files]
    print(f"Cleaning {len(jobs)} file(s) -> {args.out_dir}  (jobs={args.jobs})")

    start = time.monotonic()
    results = []
    if args.jobs > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            it = pool.map(process, jobs, chunksize=4)
            for i, r in enumerate(it, 1):
                results.append(r)
                _report(i, len(jobs), r)
    else:
        for i, job in enumerate(jobs, 1):
            r = process(job)
            results.append(r)
            _report(i, len(jobs), r)

    ok = [r for r in results if r["ok"]]
    bad = [r for r in results if not r["ok"]]
    warned = [r for r in ok if r["warnings"]]
    print(f"\nDone in {time.monotonic() - start:.0f}s: {len(ok)} cleaned, {len(bad)} failed, {len(warned)} with warnings")
    if ok:
        sizes = sorted(r["bytes"] for r in ok)
        print(f"Output size: median {sizes[len(sizes) // 2] // 1024} KB, max {sizes[-1] // 1024} KB, "
              f"total {sum(sizes) / 1_000_000:.1f} MB")
    unknown = Counter(h for r in ok for h in r["unknown_h2"])
    if unknown:
        print("\nUnrecognized top-level sections (kept as-is; add to KEEP_H2/SKIP_H2 to decide):")
        for h, n in unknown.most_common(15):
            print(f"  {n:>4}  {h}")
    for r in warned[:20]:
        print(f"  warning {r['file']}: {'; '.join(r['warnings'])}")
    for r in bad:
        print(f"  FAILED {r['file']}: {r['error']}", file=sys.stderr)
    return 1 if bad else 0


def _report(i: int, n: int, r: dict) -> None:
    status = f"ok  {r['bytes'] // 1024:>3} KB" if r["ok"] else f"FAILED ({r['error']})"
    print(f"[{i:>{len(str(n))}}/{n}] {r['file']:<34} {status}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
