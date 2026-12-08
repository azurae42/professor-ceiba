# Reporte final — Profesor Ceiba: RAG sobre Pokémon

**Equipo: PokeTilines**

**Integrantes:**

- Chin Chan Anna Sofia
- Nava Carpio Alan Roberto
- Paredes Vázquez Ian

**Fecha de entrega:** *7 de Diciembre de 2026*

## 1. Dominio y tamaño del corpus

Chatbot RAG en español sobre los 1025 Pokémon de la Pokédex nacional, con texto de WikiDex (licencia CC BY-SA 3.0). Se conservó la información de la serie principal (datos generales, biología, evolución, habilidades, movimientos, estadísticas, debilidades y curiosidades) y se descartaron anime, manga, TCG y spin-offs.

| Documentos | Palabras | Chunks | Modelo de embeddings |
| --- | --- | --- | --- |
| 1025 (8.1 MB) | 1.34 M | 13,099 | gemini-embedding-001 (768 dim, normalizados, coseno) |

## 2. Partición en chunks

Cada artículo se divide por sus secciones, no por ventanas ciegas: máximo de **300 palabras** por chunk, **solape de 50** cuando una sección larga debe cortarse y mínimo de **80 palabras** (las secciones muy cortas se fusionan con vecinas de la misma sección principal). Las razones: (1) la wiki ya separa los temas, así que un chunk suele contener una sola idea y la recuperación es más precisa; (2) 300 palabras caben de sobra en el modelo de embeddings y mantienen el prompt corto y barato; (3) el solape evita perder una frase que cae justo en un corte; (4) cada chunk empieza con «Pokémon — Sección», porque sin ese encabezado las secciones de Biología de dos Pokémon distintos serían casi indistinguibles para el vector. Resultado: mediana de 66 palabras por chunk, percentil 90 de 246 y máximo de 339.

## 3. Cuándo se abstiene

Hay dos barreras. **(a) Umbral de score:** si el chunk más cercano tiene similitud coseno menor a 0.65, la API se abstiene sin llamar a Gemini. El umbral se calibró con preguntas reales: las del dominio tuvieron un mejor score mínimo de 0.729 y las ajenas, un máximo de 0.607. **(b) Respuesta del modelo:** si hay chunks sobre el umbral pero no responden la pregunta, Gemini debe contestar NO\_EVIDENCIA y la API se abstiene. Esto atrapa lo que el umbral deja pasar: «¿cuál es la comida favorita de Pikachu?» recupera chunks de Pikachu con score alto, pero ese dato no está. El mensaje de abstención lo escribe la aplicación, no el modelo, para que nunca se rellene con conocimiento propio.

## 4. Qué hace Google AI y qué hace Chroma

**Google AI** cumple dos papeles con modelos distintos. *Embeddings:* gemini-embedding-001 convierte cada chunk y cada pregunta en un vector, el mismo modelo en ambos lados. *Generación:* Gemini redacta la respuesta en español solo desde los chunks numerados, con citas \[n\], y reescribe las preguntas de seguimiento para que se entiendan sin el historial. **ChromaDB** no calcula vectores: recibe los de Google AI, los guarda en disco junto con el texto y los metadatos, y devuelve los vecinos más cercanos por coseno (también filtra por título). FastAPI orquesta el ciclo incrustar → indexar → recuperar → generar, y Streamlit es solo un cliente HTTP de la API.

## 5. Resultados de las pruebas

Las preguntas del dominio (por ejemplo, la habilidad oculta de Bulbasaur) se responden con citas a chunks visibles en la interfaz, con su score. «¿Cuántas copas de TCG ganó Ash en el anime?» se abstiene por score (0.607). «¿Cuántos años tiene Charizard?» recibe una aclaración: es una especie sin edad única, y el dato de su longevidad no está. El índice persiste entre reinicios y generarlo costó unos US$0.42 en embeddings.

## 6. Evidencias de la entrega

- [Video y capturas](<https://drive.google.com/drive/folders/1dokXkAMDjDn2C8e7-yg1zRHcJdn5XFow?usp=drive_link>)
- [Google Drive con `data/`, `cache/` y `chroma/`](<https://drive.google.com/drive/folders/120AQY3LuxPR3MToEdwl-gXTbubp2JXuC?usp=drive_link>)
- [Repositorio en GitHub](<https://github.com/azurae42/professor-ceiba>)
