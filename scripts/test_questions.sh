#!/bin/bash

QUESTIONS=(
    "¿Qué sabemos de Pikachu?"
    "¿Cuál es la habilidad oculta de Bulbasaur?"
    "¿Qué Pokémon de tipo fantasma tiene la habilidad Levitación?"
    "¿Cuántas copas de Pokémon TCG ganó Ash en el anime?"
    "¿Cuál es la comida favorita de Pikachu?"
    "¿Cuántos años tiene Charizard?"
)
URL="localhost:8000"
OUT="test/answers.json"

curl -s "$URL/health" | python -m json.tool

for Q in "${QUESTIONS[@]}"; do
    echo "// $Q"
    curl -s -X POST $URL/query -H "Content-Type: application/json" -d  \
    "{\"question\": \"$Q\"}" | python -m json.tool
    echo ""
done | tee "$OUT"
