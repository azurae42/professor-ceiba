# Profesor Ceiba — Asistente RAG de Pokémon

Chatbot **RAG** (generación aumentada por recuperación) en español sobre los 1025 Pokémon de la Pokédex nacional, con el corpus tomado de **WikiDex**. Responde con la personalidad de un joven profesor Pokémon, **cita sus fuentes `[n]`** y **se abstiene** cuando el corpus no tiene evidencia.

```text
incrustar → indexar → recuperar top-k → generar respuesta anclada
```

> **Nota sobre la carpeta:** la raíz del proyecto es `project/` (no `rag-app/`). Todos los comandos de este README se ejecutan desde ahí.

## Arquitectura

| Capa | Tecnología | Rol |
|---|---|---|
| UI | **Streamlit** (:8501) | Cargar documentos, preguntar, ver respuesta, citas `[n]` y chunks con score. Es un cliente HTTP de la API: **nunca** habla con Chroma ni con Google AI. |
| API | **FastAPI** (:8000) | `/health`, `/ingest`, `/query`. Orquesta chunking, embeddings, búsqueda y generación. Documentada en `/docs`. |
| Índice | **ChromaDB** (`chroma/`) | Persistente en disco, métrica coseno. Guarda texto, metadatos y los vectores calculados por Google AI (Chroma **no** usa su embedder por defecto). |
| Embeddings | **Google AI** `gemini-embedding-001` | 768 dimensiones, normalizados (L2). `RETRIEVAL_DOCUMENT` para chunks y `RETRIEVAL_QUERY` para preguntas: el mismo modelo en ambos lados. |
| Generación | **Gemini** (`GEN_MODEL`, por defecto `gemini-3.1-flash-lite`) | Redacta la respuesta solo a partir de los chunks numerados, o devuelve `NO_EVIDENCIA`. |

```text
Usuario → Streamlit → HTTP JSON → FastAPI ─┬─ Google AI (embeddings)
                                           ├─ ChromaDB (persistencia + k-NN)
                                           └─ Google AI (Gemini: respuesta anclada)
```

## Puesta en marcha

### 1. Entorno

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Probado con Python 3.14; requiere 3.11 o superior.

### 2. Clave de Google AI

Obtén una clave gratuita en [Google AI Studio](https://aistudio.google.com/apikey) y colócala en `.env` (que no se sube a git):

```bash
cp .env.example .env
# edita .env y completa GOOGLE_API_KEY=...
```

### 3. Corpus e índice

**IMPORTANTE**. `data/`, `cache/` y `chroma/` no están en el repositorio por su tamaño. Descárgalos de la [carpeta de Google Drive](<https://drive.google.com/drive/folders/120AQY3LuxPR3MToEdwl-gXTbubp2JXuC?usp=drive_link>) y descomprime cada zip en la raíz del proyecto, de modo que existan las carpetas `data/`, `cache/` y `chroma/`.

| Carpeta | Contenido | ¿Hace falta? |
|---|---|---|
| `chroma/` | Índice ya construido (13,099 chunks con sus vectores) | **Solo para probar el chatbot basta con esta.** |
| `data/` | 1025 archivos `.md` limpios (8.1 MB), el corpus | Para reindexar o inspeccionar el corpus |
| `cache/` | HTML crudo de WikiDex + `pokedex.csv` | Solo para volver a ejecutar la limpieza |

El índice se creó con `chromadb==1.5.9`; usa esa versión para abrirlo. Si prefieres reconstruirlo desde cero, ve a [Reconstruir el corpus](#reconstruir-el-corpus-y-el-índice).

> **Importante sobre las cuotas de Google AI:** el funcionamiento completo requiere **al menos el nivel 1 (con facturación activada)**. El nivel gratuito permite solo 1000 textos de embeddings por día, así que reconstruir el índice con él se detiene tras unos 1000 chunks (unos 75 Pokémon, en orden de Pokédex). Con un índice parcial el chatbot funciona, pero se abstiene en las preguntas sobre los Pokémon que no se indexaron. Usar el zip de `chroma/` evita el problema: *hacer preguntas* solo consume unos pocos tokens por consulta y funciona con el nivel gratuito, dentro de sus límites de uso.

### 4. Levantar API y UI

En dos terminales, con el venv activo:

```bash
# terminal 1: API
uvicorn app.main:app --reload --port 8000     # documentación: http://localhost:8000/docs

# terminal 2: interfaz
streamlit run ui/streamlit_app.py             # http://localhost:8501
```

La UI busca la API en `http://localhost:8000`; se cambia con la variable de entorno `API_URL`.

### 5. Probar una pregunta

Desde la interfaz, o directamente contra la API:

```bash
curl -s localhost:8000/health | python -m json.tool

curl -s -X POST localhost:8000/query -H "Content-Type: application/json" \
  -d '{"question": "¿Cuál es la habilidad oculta de Bulbasaur?"}' | python -m json.tool
```

La respuesta incluye `answer`, `abstained`, `reason`, `best_score`, `citations` (los chunks citados con `[n]`) y `retrieved` (todo lo que recibió Gemini, en el orden del prompt).

Para una tanda de preguntas dentro y fuera de dominio (guarda `test/answers.json`):

```bash
scripts/test_questions.sh
```

## Cómo funciona

### Corpus

- **Fuente:** los 1025 artículos de Pokémon de la Pokédex nacional de [WikiDex](https://www.wikidex.net), la wiki en español.
- **Limpieza** (`scripts/clean_pokedex.py`): un Markdown por Pokémon, con front matter YAML (`idx, name, url, source, types, generation, category`) y las secciones de la serie principal: datos generales, etimología, biología, evolución, descripción de la Pokédex, localización, movimientos (último juego), características de combate, debilidades y resistencias, y curiosidades.
- **Excluido:** anime, manga, TCG, spin-offs, eventos, sprites y galerías.
- **Tamaño:** 1025 documentos, 1.34 M de palabras, 13,099 chunks.

### Chunking (`app/chunk.py`)

Parte por secciones del artículo, no por ventanas ciegas: tamaño máximo de **300 palabras**, solape de **50**, y las secciones de menos de **80 palabras** se fusionan con vecinas de la misma sección superior. Cada chunk empieza con `"<Pokémon> — <Sección > Subsección>"`, así el texto indexado siempre dice de qué Pokémon y de qué parte habla. Resultado: mediana de 66 palabras por chunk, p90 de 246, máximo de 339. El id de cada chunk es `<n.º de Pokédex>-<posición>` (por ejemplo `0025-003`) y sus metadatos guardan fuente, título, sección, posición, tipos y URL del artículo.

### Recuperación (`app/retrieve.py`)

Top-k por similitud coseno sobre el embedding de la pregunta (`k` por defecto 5, configurable de 1 a 10). Además, si la pregunta nombra a un Pokémon, se hace una búsqueda adicional filtrada por ese título y sus chunks se colocan primero (si no, los chunks de otros Pokémon con textos parecidos pueden desplazar al correcto).

### Preguntas de seguimiento

La UI envía los últimos mensajes de la conversación. Si hay historial, Gemini reescribe primero la última pregunta como una pregunta independiente (por ejemplo, "sí" tras "¿Te gustaría conocer más sobre sus habilidades?" pasa a ser "¿Cuáles son las habilidades de Pikachu?"). La reescritura solo resuelve referencias; no responde ni agrega datos. La pregunta reescrita se usa para la recuperación, la generación y la caché, y se devuelve en `standalone_question`.

### Cuándo se abstiene

Dos barreras, documentadas porque la segunda atrapa lo que la primera deja pasar:

1. **Umbral de score.** Si el mejor chunk tiene similitud coseno `< MIN_SCORE` (**0.65**), la API se abstiene sin llamar a Gemini (`reason: low_score`). El umbral se calibró con `python -m scripts.calibrate`: en 5 preguntas del dominio el mejor score mínimo fue 0.729 y en 5 preguntas ajenas el máximo fue 0.607.
2. **El modelo.** Si hay chunks que superan el umbral pero no responden la pregunta, Gemini debe contestar `NO_EVIDENCIA` y la API se abstiene (`reason: model_no_evidence`). Por ejemplo, "¿Cuál es la comida favorita de Pikachu?" recupera chunks de Pikachu con score alto, pero el modelo reconoce que el dato no está.

Si el índice está vacío: `reason: empty_index`. La abstención nunca rellena con conocimiento propio del modelo, y la API no devuelve 500 por una pregunta fuera de dominio; los fallos de Google AI se devuelven como 503 con un mensaje legible.

### Personalidad

El Profesor Ceiba es joven, sereno y profesional: responde con 1 a 3 oraciones, sin adornos de apertura, y cuando respondió todo lo preguntado cierra con una pregunta breve que invita a profundizar. La personalidad solo afecta el tono: las reglas de contenido (usar solo la evidencia, citar `[n]`, abstenerse) van primero en el prompt y tienen prioridad. También sabe admitir lo que no tiene: si una pregunta pide una lista, la presenta como "algunos" e indica que probablemente haya más; si trata a una especie como un individuo ("¿cuántos años tiene Charizard?"), aclara la confusión en lugar de inventar.

### Qué hace cada pieza

- **Google AI (embeddings):** convierte cada chunk y cada pregunta en un vector de 768 dimensiones.
- **ChromaDB:** persiste chunks, metadatos y vectores, y devuelve los vecinos más cercanos. Reiniciar la API no borra el índice.
- **Google AI (Gemini):** redacta la respuesta final desde los chunks numerados y reescribe las preguntas de seguimiento.
- **FastAPI:** une todo y es la única puerta de entrada; la UI no accede directamente a Chroma ni a Google.

## API

| Endpoint | Descripción |
|---|---|
| `GET /health` | Estado de la API, presencia de la clave, modelo, umbral y estado de Chroma (número de chunks). |
| `POST /ingest` | Indexa archivos `.md`/`.txt` subidos (`files`) o rutas dentro de `data/` o `uploads/` (`paths`). Con `wait=true` espera el resultado; sin él corre en segundo plano y se consulta en `GET /ingest/jobs/{job_id}`. Responde cuántos documentos y chunks indexó. Errores: 400 ruta o envío inválido, 415 formato no soportado, 409 ya hay una indexación en curso, 503 falta la clave. |
| `POST /query` | Cuerpo `{question, top_k?, source?, history?}`. Responde `answer`, `abstained`, `reason`, `best_score`, `citations`, `retrieved`, `cached` y `standalone_question`. Pregunta en blanco: 422. |

Hay una caché en memoria de respuestas (clave: pregunta reescrita, `top_k` y `source`) para no repetir llamadas de pago. La API admite CORS desde `localhost:8501`.

## Configuración (`.env`)

| Variable | Por defecto | Descripción |
|---|---|---|
| `GOOGLE_API_KEY` | — | Clave de Google AI Studio (obligatoria) |
| `GEN_MODEL` | `gemini-3.1-flash-lite` | Modelo de generación |
| `TOP_K` | `5` | Chunks recuperados por pregunta |
| `MIN_SCORE` | `0.65` | Umbral de abstención (coseno) |
| `MAX_OUTPUT_TOKENS` | `700` | Tope de la respuesta generada |
| `EMBED_RPM` / `EMBED_TPM` | ver `.env.example` | Límites de la API al indexar |

## Reconstruir el corpus y el índice

Solo hace falta si no usas el zip de `chroma/`.

```bash
python -m scripts.fetch_pokedex   # descarga la lista nacional y los 1025 artículos a cache/
python -m scripts.clean_pokedex   # genera un .md limpio por Pokémon en data/
python -m app.ingest data/        # chunkifica, incrusta con Google AI y guarda en chroma/
```

- **Descarga:** los 1025 artículos tardan unos 35 minutos (el script espera entre peticiones para ser amable con WikiDex) y se puede interrumpir y reanudar. La limpieza dura segundos.
- **Costo y tiempo:** el corpus completo son unos 2.5–2.8 M de tokens de embeddings; indexarlo costó aproximadamente US$0.42 y tardó unos 6 a 7 minutos con límites de pago.
- **Nivel gratuito:** permite 1000 textos de embeddings por día, así que el corpus completo tomaría unos 14 días: la indexación se detiene al llegar al tope y se reanuda con el mismo comando al día siguiente. Usa `--range A-B` (por número de Pokédex) o `--max-texts N` para ir por tandas.
- La ingesta es **idempotente**: los chunks cuyo id ya existe se omiten. Si cambias los parámetros de chunking, borra `chroma/` antes de reindexar; de lo contrario los vectores guardados quedarían desactualizados.
- `python -m app.ingest data/ --dry-run` muestra cuántos chunks y textos se enviarían, sin llamar a Google.

## Estructura del repositorio

```text
project/
  app/        config chunk embed ingest store retrieve generate main
  scripts/    fetch_pokedex.py · clean_pokedex.py · calibrate.py (calibración del umbral) · quota_probe.py · test_questions.sh
  ui/         streamlit_app.py
  test/       answers.json (salida de test_questions.sh)
  .env.example  requirements.txt
  data/  cache/  chroma/        (no versionadas: ver «Corpus e índice»)
```

## Alcance y limitaciones

- El corpus son solo las fichas de los 1025 Pokémon. Las preguntas sobre el anime, el manga, el TCG, personajes humanos o temas ajenos a Pokémon quedan fuera y se abstiene.
- Los movimientos corresponden al último juego de cada ficha, no a todas las generaciones.
- La recuperación es semántica: una pregunta que pide "todos" los Pokémon con cierta característica solo ve los `k` chunks más cercanos y puede quedar incompleta. Tampoco ordena ni compara ("el más fuerte") por cálculo, solo por el texto recuperado.
- La respuesta puede variar entre ejecuciones (temperatura 0.5).
- Reconstruir el índice completo requiere al menos el nivel 1 de Google AI (ver «Corpus e índice»).

## Créditos y licencia del contenido

El texto del corpus proviene de [WikiDex](https://www.wikidex.net) y está bajo la licencia **CC BY-SA 3.0** ([términos](https://www.wikidex.net/wiki/WikiDex:Copyrights)). El corpus derivado de `data/` se distribuye bajo la misma licencia; el campo `url` del front matter de cada archivo enlaza su artículo de origen. No se incluyen imágenes.

## Evidencias de la entrega

- [Video y capturas](<https://drive.google.com/drive/folders/1dokXkAMDjDn2C8e7-yg1zRHcJdn5XFow?usp=drive_link>)
- [Google Drive con `data/`, `cache/` y `chroma/`](<https://drive.google.com/drive/folders/120AQY3LuxPR3MToEdwl-gXTbubp2JXuC?usp=drive_link>)
- [Repositorio en GitHub](<https://github.com/azurae42/professor-ceiba>)
