#!/usr/bin/env python3
"""fetch-pokedex.py — download the raw WikiDex HTML for every released Pokémon.

Layout (all relative to the project root):
    cache/national_pokedex.html   National Pokédex list page (fetched if missing)
    cache/pokedex.csv             idx,name,url — generated from the list page
    cache/<idx>_<name>.html       one raw article per Pokémon, e.g. 0025_pikachu.html
    data/                         reserved for the cleaner script's output

Re-running is safe: anything already in cache/ is skipped, so an interrupted
run just resumes where it stopped.

Usage:
    python -m scripts.fetch_pokedex.py              # everything that's missing
    python -m scripts.fetch_pokedex.py --limit 10   # only 10 downloads, handy for a test run

Dependencies:  pip install requests beautifulsoup4 lxml
"""

import argparse
import csv
import random
import re
import sys
import time
import unicodedata
from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "cache"
DATA_DIR = ROOT / "data"

BASE_URL = "https://www.wikidex.net"
INDEX_URL = BASE_URL + "/wiki/Lista_de_Pok%C3%A9mon"
INDEX_HTML = CACHE_DIR / "national_pokedex.html"
INDEX_CSV = CACHE_DIR / "pokedex.csv"

# Be a polite, identifiable client. Add your contact info if you like.
USER_AGENT = "pokemon-rag-class-project/0.1 (university AI course; personal, non-commercial)"

MAX_RETRIES = 4
TIMEOUT = 30  # seconds
MIN_PAGE_BYTES = 5_000  # anything smaller is almost certainly an error page


# --------------------------------------------------------------------------- #
# Parsing the national Pokédex page
# --------------------------------------------------------------------------- #
def slugify(name: str) -> str:
    """Lowercase, filesystem-safe version of a Pokémon name.

    Nidoran♀ -> nidoran-f   Mr. Mime -> mr-mime   Flabébé -> flabebe
    Farfetch’d -> farfetchd   Type: Null -> type-null   Porygon-Z -> porygon-z
    """
    name = name.replace("♀", "-f").replace("♂", "-m")
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    name = name.lower().replace("'", "").replace("’", "").replace(".", "")
    return re.sub(r"[^a-z0-9]+", "-", name).strip("-")


def parse_index(html: str) -> list[dict]:
    """Return [{idx, name, url}, ...] for every released Pokémon, in dex order.

    WikiDex tables (`table.tabpokemon`) have columns: # | Nombre | Tipos | Japonés.
    Rows we deliberately skip:
      * alternate forms (Alola, Galar, Hisui, Paldea, ...): the main row uses
        `rowspan`, so subsequent form rows start directly with the name cell
        and fail the 4-digit index match
      * unreleased Pokémon: their index is not a 4-digit number (e.g. "????")
    """
    soup = BeautifulSoup(html, "lxml")
    rows, seen = [], set()

    for table in soup.select("table.tabpokemon"):
        for tr in table.find_all("tr"):
            cells = tr.find_all("td", recursive=False)
            if len(cells) < 2:
                continue
            m = re.fullmatch(r"(\d{4})", cells[0].get_text(strip=True))
            if not m:
                continue  # alt form row (shifted by rowspan), unreleased, or header
            link = cells[1].find("a", href=True)
            if link is None:
                continue
            idx = int(m.group(1))
            if idx in seen:
                continue
            seen.add(idx)
            rows.append(
                {
                    "idx": f"{idx:04d}",
                    "name": link.get_text(strip=True),
                    "url": urljoin(BASE_URL, link["href"]),
                }
            )

    rows.sort(key=lambda r: r["idx"])
    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["idx", "name", "url"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def html_path(row: dict) -> Path:
    return CACHE_DIR / f"{row['idx']}_{slugify(row['name'])}.html"


# --------------------------------------------------------------------------- #
# Downloading
# --------------------------------------------------------------------------- #
class FetchError(Exception):
    pass


class Throttle:
    """Enforces a minimum gap between requests.

    The gap starts at `base`, doubles whenever the server pushes back
    (429/5xx/timeouts), and drifts back down toward `base` after successes.
    """

    def __init__(self, base: float):
        self.base = base
        self.delay = base
        self._last = 0.0

    def wait(self) -> None:
        gap = self.delay * random.uniform(0.9, 1.2)  # small jitter
        remaining = self._last + gap - time.monotonic()
        if remaining > 0:
            time.sleep(remaining)
        self._last = time.monotonic()

    def slow_down(self) -> None:
        self.delay = min(self.delay * 2, 60.0)

    def speed_up(self) -> None:
        self.delay = max(self.base, self.delay * 0.9)


def base_delay_for(batch_size: int) -> float:
    """Seconds between requests, scaled to how many pages we're about to pull."""
    if batch_size <= 5:
        return 0.5
    if batch_size <= 50:
        return 1.0
    if batch_size <= 250:
        return 1.5
    return 2.0  # full run: ~35 min for 1025 pages


def fetch_text(session: requests.Session, url: str, throttle: Throttle) -> str:
    """GET a page with throttling and retries. Raises FetchError on failure."""
    last_problem = "unknown error"
    for attempt in range(MAX_RETRIES + 1):
        throttle.wait()
        try:
            resp = session.get(url, timeout=TIMEOUT)
        except requests.RequestException as exc:
            last_problem = f"{type(exc).__name__}: {exc}"
            throttle.slow_down()
            time.sleep(min(2**attempt, 30))
            continue

        if resp.status_code == 200:
            text = resp.text
            if len(text) < MIN_PAGE_BYTES or "</html>" not in text.lower():
                last_problem = f"suspicious response ({len(text)} bytes)"
                throttle.slow_down()
                continue
            throttle.speed_up()
            return text

        if resp.status_code in (429, 500, 502, 503, 504):
            last_problem = f"HTTP {resp.status_code}"
            throttle.slow_down()
            retry_after = resp.headers.get("Retry-After", "")
            wait = int(retry_after) if retry_after.isdigit() else 2 ** (attempt + 1)
            time.sleep(min(wait, 120))
            continue

        raise FetchError(f"HTTP {resp.status_code}")  # 404 etc.: retrying won't help

    raise FetchError(f"gave up after {MAX_RETRIES + 1} attempts ({last_problem})")


def save_atomic(path: Path, text: str) -> None:
    """Write via a temp file so an interrupted run never leaves a half-written page."""
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def fmt_eta(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description="Fetch WikiDex pages for the full National Pokédex.")
    ap.add_argument("--limit", type=int, default=None, help="download at most N missing pages (for testing)")
    args = ap.parse_args()

    CACHE_DIR.mkdir(exist_ok=True)
    DATA_DIR.mkdir(exist_ok=True)

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    # 1) National Pokédex list page
    if INDEX_HTML.exists() and INDEX_HTML.stat().st_size > 0:
        print(f"Using cached {INDEX_HTML.relative_to(ROOT)}")
        index_html = INDEX_HTML.read_text(encoding="utf-8")
    else:
        print(f"Fetching {INDEX_URL}")
        try:
            index_html = fetch_text(session, INDEX_URL, Throttle(0.5))
        except FetchError as exc:
            print(f"Could not fetch the Pokédex list: {exc}", file=sys.stderr)
            return 1
        save_atomic(INDEX_HTML, index_html)

    # 2) pokedex.csv
    rows = parse_index(index_html)
    if not rows:
        print("No Pokémon rows found in the list page — did WikiDex's layout change?", file=sys.stderr)
        return 1
    write_csv(rows, INDEX_CSV)

    expected = set(range(1, int(rows[-1]["idx"]) + 1))
    gaps = sorted(expected - {int(r["idx"]) for r in rows})
    print(f"Wrote {INDEX_CSV.relative_to(ROOT)}: {len(rows)} Pokémon (#{rows[0]['idx']}–#{rows[-1]['idx']})")
    if gaps:
        print(f"  warning: missing dex numbers {gaps[:10]}{'…' if len(gaps) > 10 else ''}", file=sys.stderr)

    # 3) Work out what still needs downloading
    batch = [r for r in rows if not (html_path(r).exists() and html_path(r).stat().st_size > 0)]
    cached = len(rows) - len(batch)
    if args.limit is not None:
        batch = batch[: args.limit]
    print(f"{cached} already cached, {len(batch)} to download")
    if not batch:
        print("Nothing to do.")
        return 0

    throttle = Throttle(base_delay_for(len(batch)))
    print(f"Throttle: ~{throttle.base:.1f}s between requests (backs off automatically on errors)")

    failed, start = [], time.monotonic()
    try:
        for i, row in enumerate(batch, 1):
            path = html_path(row)
            try:
                text = fetch_text(session, row["url"], throttle)
                save_atomic(path, text)
                status = f"ok  {len(text) // 1024} KB"
            except FetchError as exc:
                failed.append((row, str(exc)))
                status = f"FAILED ({exc})"

            elapsed = time.monotonic() - start
            eta = fmt_eta(elapsed / i * (len(batch) - i))
            print(f"[{i:>{len(str(len(batch)))}}/{len(batch)}] {path.name:<34} {status:<18} ETA {eta}", flush=True)
    except KeyboardInterrupt:
        print("\nInterrupted — re-run to resume; finished pages are kept.")
        return 130

    print(f"\nDone in {fmt_eta(time.monotonic() - start)}: {len(batch) - len(failed)} downloaded, {len(failed)} failed")
    if failed:
        print("Failed (re-run the script to retry them):", file=sys.stderr)
        for row, why in failed:
            print(f"  {row['idx']} {row['name']}: {why}  {row['url']}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
