# Profesor Ceiba (nombre tentativo) — Asistente RAG de Pokémon

> **Nota sobre el nombre:** El nombre del proyecto sigue la tradición de nombres de árboles de los profesores Pokémon. Actualmente está planteado como **Profesor Ceiba**, con **Profesor Pentandra** como alternativa en evaluación.

## Descripción del proyecto

Este proyecto consiste en el desarrollo de un chatbot basado en **RAG (Generación Aumentada por Recuperación)** que adopta la personalidad de un profesor Pokémon para responder preguntas en español sobre el universo principal de la franquicia, basándose estrictamente en evidencia recuperada y citando sus fuentes `[n]`.

El flujo general del sistema sigue el ciclo:

```text
incrustar → indexar → recuperar top-k → generar respuesta anclada
```

## Arquitectura y Stack Tecnológico

El sistema se construirá respetando la siguiente separación de responsabilidades:

| Capa | Tecnología | Rol confirmado |
|---|---|---|
| **UI** | **Streamlit** | Interfaz web para cargar documentos, realizar consultas y visualizar respuestas, citas `[n]` y scores. Se comunica únicamente con FastAPI vía HTTP. |
| **API** | **FastAPI** | Backend con endpoints documentados (`/health`, `/ingest`, `/query`) encargado de orquestar el chunking, embeddings, búsqueda y generación. |
| **Base Vectorial** | **ChromaDB** | Almacenamiento vectorial persistente en disco (`chroma/`) para guardar chunks, metadatos y embeddings calculados previamente. |
| **Embeddings y Generación** | **Google AI (Gemini)** | Generación de vectores (embeddings) para documentos y consultas, así como generación de respuestas ancladas en español con capacidad de abstención. |

## Alcance del dominio y estrategia de datos

* **Fuente principal:** Scraping selectivo y limpieza de artículos de **Bulbapedia** convertidos a archivos locales en formato Markdown/texto dentro de `data/`.
* **Contenido incluido:**
  * Juegos principales y sus mecánicas.
  * Lore del mundo Pokémon y especies.
  * Referencias al anime principal.
* **Contenido excluido:**
  * Eventos del mundo real (distribuciones, torneos, promociones).
  * Juego de cartas coleccionables (TCG).
  * *En evaluación:* La inclusión de contenido del manga permanece pendiente de decisión.

### Corpus inicial para pruebas (Prueba piloto)

Para validar el pipeline completo (scraping, limpieza, chunking, indexación en ChromaDB y consultas con citas), se utilizará un conjunto inicial de **6 documentos** extraídos de Bulbapedia:

1. **Pikachu** (especie / lore / biología).
2. **Tipo Eléctrico** (mecánica de tipos).
3. **Un movimiento de tipo Eléctrico** (mecánica de movimientos).
4. **Ash Ketchum** (personaje del anime).
5. **Profesor Oak** (personaje / lore / anime).
6. **Primer episodio del anime** (*¡Pokémon, yo te elijo!* / episodio donde Ash recibe a Pikachu del Profesor Oak).

## Reglas de comportamiento confirmadas

* **Respuestas ancladas:** El modelo responderá únicamente con la información presente en los fragmentos recuperados, incluyendo referencias `[n]` visibles en la interfaz.
* **Abstención:** Ante preguntas fuera de dominio o sin evidencia suficiente en el corpus, el sistema deberá abstenerse explícitamente en lugar de inventar información o recurrir a conocimiento externo no indexado.
* **Persistencia:** El índice de ChromaDB se almacenará localmente en disco para conservar los documentos entre reinicios del servidor.

## Estado actual del desarrollo

* [x] Definición de temática, persona del asistente y alcance del canon.
* [x] Selección de Bulbapedia como fuente de datos y definición del corpus piloto (6 páginas).
* [ ] Implementación del scraper y limpieza de HTML a Markdown.
* [ ] Desarrollo de la API en FastAPI (`/health`, `/ingest`, `/query`).
* [ ] Integración de embeddings y generación con Google AI + persistencia en ChromaDB.
* [ ] Construcción de la interfaz en Streamlit y pruebas con preguntas dentro y fuera de dominio.