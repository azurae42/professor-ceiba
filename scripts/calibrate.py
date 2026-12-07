"""calibrate.py — pick MIN_SCORE from real numbers (run AFTER indexing; ~10 embedding calls).

    python -m scripts.calibrate
    python -m scripts.calibrate "¿Qué come Snorlax?" "¿Quién fue el primer presidente de México?"

Prints the best chunk score for in-domain and out-of-domain questions. Put MIN_SCORE (in .env)
between the two groups: below the lowest in-domain score, above the highest out-of-domain one.
"""

import sys

from app.embed import Embedder
from app.retrieve import Retriever
from app.store import Store

IN_DOMAIN = [
    "¿De qué tipo es Pikachu?",
    "¿Cuáles son las debilidades de Charizard?",
    "¿En qué Pokémon puede evolucionar Eevee?",
    "¿Cuál es la habilidad oculta de Bulbasaur?",
    "¿Qué significa el nombre de Miraidon?",
]
OUT_OF_DOMAIN = [
    "¿Cómo se prepara el mole poblano?",
    "¿Quién ganó el mundial de fútbol de 2018?",
    "¿Cuál es la capital de Mongolia?",
    "Explícame cómo funciona un transistor",
    "¿Cuántas copas de Pokémon TCG ganó Ash en el anime?",   # Pokémon-flavoured but outside the corpus
]


def main() -> int:
    store = Store()
    if store.count() == 0:
        print("The index is empty: run `python -m app.ingest data/` first.")
        return 1
    r = Retriever(store, Embedder())
    custom = sys.argv[1:]
    groups = [("custom", custom)] if custom else [("IN-DOMAIN", IN_DOMAIN), ("OUT-OF-DOMAIN", OUT_OF_DOMAIN)]
    for label, qs in groups:
        print(f"\n== {label} ==")
        scores = []
        for q in qs:
            hits = r.retrieve(q, 5)
            top = hits[0] if hits else None
            scores.append(top.score if top else 0.0)
            print(f"{scores[-1]:.3f}  {q}\n         -> {top.title + ' | ' + top.section if top else '(sin resultados)'}")
        print(f"   min {min(scores):.3f}  max {max(scores):.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
