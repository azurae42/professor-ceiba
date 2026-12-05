#!/bin/bash

OUT_DIR="../cache/raw"

mkdir -p "$OUT_DIR"

while IFS='|' read -r slug url; do
  if [[ "$slug" =~ ^#. ]] || [ -z "$slug" ]; then
    continue
  fi

  out="$OUT_DIR/${slug}.html"
  if [[ -s "$out" ]]; then
    echo "Skipping existing: $out"
    continue
  fi

  echo "Fetching $slug..."
  code=$(curl -sS -L --compressed \
    -A "ProfesorCeibaScraper/0.1 (AI course RAG prototype)" \
    -w "%{http_code}" -o "$out" "$url")
  echo "  -> HTTP $code"
  [[ "$code" -eq 200 ]] || rm -f "$out"

  sleep 2
done < urls.txt
