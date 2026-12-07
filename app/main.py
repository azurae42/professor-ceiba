"""main.py — FastAPI: /health, /ingest (+ job status), /query.

    uvicorn app.main:app --reload --port 8000        (docs at http://localhost:8000/docs)

Streamlit never talks to Chroma or Google AI: everything goes through these endpoints.
"""

from __future__ import annotations

import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from . import config
from .embed import Embedder, EmbeddingError, QuotaExhausted
from .generate import ABSTAIN_MESSAGE, GenerationError, Generator, cited_numbers
from .ingest import IngestResult, ingest_paths
from .retrieve import Retriever
from .store import Store

app = FastAPI(
    title="Pokémon RAG API",
    description="Ingest cleaned WikiDex articles, search them in ChromaDB (Google AI embeddings) "
                "and answer with Gemini, citing the evidence or abstaining.",
    version="1.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501", "http://127.0.0.1:8501"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------------------------------- #
# Lazily-built services (so /health works even if the key is missing)
# --------------------------------------------------------------------------- #
class Services:
    def __init__(self) -> None:
        self._store: Store | None = None
        self._embedder: Embedder | None = None
        self._generator: Generator | None = None
        self._retriever: Retriever | None = None
        self.lock = threading.Lock()

    @property
    def store(self) -> Store:
        if self._store is None:
            self._store = Store()
        return self._store

    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = Embedder()           # raises EmbeddingError if no key
        return self._embedder

    @property
    def generator(self) -> Generator:
        if self._generator is None:
            self._generator = Generator()
        return self._generator

    @property
    def retriever(self) -> Retriever:
        if self._retriever is None:
            self._retriever = Retriever(self.store, self.embedder)
        return self._retriever


S = Services()
JOBS: dict[str, dict] = {}
CACHE: "OrderedDict[tuple, dict]" = OrderedDict()     # question -> response (saves quota/money)
CACHE_MAX = 128


# --------------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------------- #
class HistoryMessage(BaseModel):
    role: str = Field(..., description="'user' o 'assistant'")
    content: str = Field(..., max_length=2000)


class QueryRequest(BaseModel):
    question: str = Field(..., description="Pregunta en lenguaje natural")
    top_k: int | None = Field(None, ge=1, le=10, description=f"Chunks a recuperar (por defecto {config.TOP_K})")
    source: str | None = Field(None, description="Opcional: limitar la búsqueda a un archivo, p. ej. 0025_pikachu.md")
    history: list[HistoryMessage] = Field(default_factory=list, max_length=12,
                                          description="Mensajes previos de la conversación (para preguntas de seguimiento)")

class Citation(BaseModel):
    n: int
    id: str
    source: str
    title: str
    section: str
    text: str
    score: float
    cited: bool


class QueryResponse(BaseModel):
    answer: str
    abstained: bool
    reason: str | None = None
    best_score: float | None = None
    citations: list[Citation]       # chunks the answer actually cites ([n])
    retrieved: list[Citation]       # everything retrieved, in prompt order
    cached: bool = False
    standalone_question: str | None = None   # the question as rewritten from the history (None if unchanged)

# --------------------------------------------------------------------------- #
# /health
# --------------------------------------------------------------------------- #
@app.get("/health", tags=["status"])
def health() -> dict:
    out = {"status": "ok", "google_key": bool(config.GOOGLE_API_KEY),
           "gen_model": config.GEN_MODEL, "min_score": config.MIN_SCORE}
    try:
        out["chroma"] = {"ok": True, "chunks": S.store.count(), "path": str(S.store.path)}
    except Exception as exc:
        out["chroma"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    return out


# --------------------------------------------------------------------------- #
# /ingest
# --------------------------------------------------------------------------- #
def _safe_paths(raw: str) -> list[Path]:
    allowed = [config.DATA_DIR.resolve(), config.UPLOAD_DIR.resolve()]
    out = []
    for item in [x.strip() for x in raw.split(",") if x.strip()]:
        p = Path(item).expanduser().resolve()
        if not any(p == a or a in p.parents for a in allowed):
            raise HTTPException(400, f"Ruta fuera de las carpetas permitidas ({', '.join(map(str, allowed))}): {item}")
        if not p.exists():
            raise HTTPException(404, f"No existe: {item}")
        out.append(p)
    return out


def _result_dict(r: IngestResult) -> dict:
    return {"status": r.status, "documents": r.files, "chunks_total": r.chunks_total,
            "chunks_indexed": r.chunks_added, "chunks_skipped": r.chunks_skipped, "message": r.message}


def _run_job(job_id: str, paths: list[Path], dex_range, max_texts) -> None:
    job = JOBS[job_id]
    try:
        res = ingest_paths(paths, S.embedder, S.store, dex_range, max_texts,
                           on_progress=lambda done, total: job.update(done=done, total=total))
        job.update(_result_dict(res))
        S.retriever.refresh_names() if S._retriever else None
    except Exception as exc:
        job.update(status="error", message=f"{type(exc).__name__}: {exc}")
    job["finished_at"] = time.time()


@app.post("/ingest", tags=["ingest"], summary="Indexa documentos (.md / .txt) subidos o rutas del servidor")
def ingest(
    files: list[UploadFile] = File(default=[], description="Archivos .md o .txt"),
    paths: str = Form("", description="Rutas separadas por coma, dentro de data/ o uploads/"),
    dex_range: str = Form("", description="Opcional, p. ej. 1-151 (solo archivos NNNN_nombre.md)"),
    max_texts: int | None = Form(None, description="Opcional: tope de chunks nuevos a embeber"),
    wait: bool = Form(False, description="true = esperar a que termine (para pocos documentos)"),
) -> dict:
    todo: list[Path] = _safe_paths(paths)
    config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    for f in files:
        name = Path(f.filename or "").name
        if Path(name).suffix.lower() not in (".md", ".txt"):
            raise HTTPException(415, f"Formato no soportado: {name}. Usa .md o .txt")
        dest = config.UPLOAD_DIR / name
        dest.write_bytes(f.file.read())
        todo.append(dest)
    if not todo:
        raise HTTPException(400, "No se recibió ningún archivo ni ruta.")

    rng = None
    if dex_range.strip():
        lo, _, hi = dex_range.strip().partition("-")
        try:
            rng = (int(lo), int(hi or lo))
        except ValueError:
            raise HTTPException(400, "dex_range debe verse como 1-151")

    if any(j.get("status") == "running" for j in JOBS.values()):
        raise HTTPException(409, "Ya hay una indexación en curso; consulta /ingest/jobs/{job_id}")
    try:
        S.embedder  # fail fast with a clear message if the key is missing
    except EmbeddingError as exc:
        raise HTTPException(503, str(exc))

    job_id = uuid.uuid4().hex[:8]
    JOBS[job_id] = {"job_id": job_id, "status": "running", "done": 0, "total": 0, "started_at": time.time()}
    if wait:
        _run_job(job_id, todo, rng, max_texts)
    else:
        threading.Thread(target=_run_job, args=(job_id, todo, rng, max_texts), daemon=True).start()
    return JOBS[job_id]


@app.get("/ingest/jobs/{job_id}", tags=["ingest"], summary="Estado de una indexación")
def ingest_job(job_id: str) -> dict:
    if job_id not in JOBS:
        raise HTTPException(404, "job_id desconocido")
    return JOBS[job_id]


# --------------------------------------------------------------------------- #
# /query
# --------------------------------------------------------------------------- #
def _abstain(reason: str, retrieved: list[Citation], best: float | None, message: str = ABSTAIN_MESSAGE) -> QueryResponse:
    return QueryResponse(answer=message, abstained=True, reason=reason, best_score=best,
                         citations=[], retrieved=retrieved)


@app.post("/query", response_model=QueryResponse, tags=["query"], summary="Pregunta con respuesta anclada en evidencia")
def query(req: QueryRequest) -> QueryResponse:
    original = req.question.strip()
    if not original:
        raise HTTPException(422, "La pregunta está en blanco.")
    k = req.top_k or config.TOP_K

    question = original                                            # NEW: follow-ups become standalone questions
    if req.history:
        try:
            question = S.generator.condense(original, [m.model_dump() for m in req.history])
        except GenerationError as exc:
            raise HTTPException(503, f"Error del modelo de generación: {exc}")

    key = (" ".join(question.lower().split()), k, req.source)      # NEW: cache on the rewritten question
    if key in CACHE:
        CACHE.move_to_end(key)
        return CACHE[key].model_copy(update={"cached": True})

    if S.store.count() == 0:
        return _abstain("empty_index", [], None,
                        "El índice está vacío: indexa documentos primero (POST /ingest).")
    try:
        hits = S.retriever.retrieve(question, k, req.source)
    except QuotaExhausted as exc:
        raise HTTPException(503, f"Cuota diaria de embeddings agotada: {str(exc)[:200]}")
    except EmbeddingError as exc:
        raise HTTPException(503, f"Error de embeddings: {exc}")

    retrieved = [Citation(n=i, id=h.id, source=h.source, title=h.title, section=h.section,
                          text=h.text, score=h.score, cited=False) for i, h in enumerate(hits, 1)]
    best = hits[0].score if hits else None
    if not hits or best < config.MIN_SCORE:
        resp = _abstain("low_score", retrieved, best)
    else:
        try:
            answer, abstained = S.generator.answer(question, hits)
        except GenerationError as exc:
            raise HTTPException(503, f"Error del modelo de generación: {exc}")
        if abstained:
            resp = _abstain("model_no_evidence", retrieved, best)
        else:
            nums = cited_numbers(answer)
            for c in retrieved:
                c.cited = c.n in nums
            cites = [c for c in retrieved if c.cited] or retrieved
            resp = QueryResponse(answer=answer, abstained=False, best_score=best,
                                 citations=cites, retrieved=retrieved)

    resp.standalone_question = question if question != original else None   # NEW
    CACHE[key] = resp
    if len(CACHE) > CACHE_MAX:
        CACHE.popitem(last=False)
    return resp
