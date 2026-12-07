"""streamlit_app.py — Profesor Ceiba: Streamlit front end.

Pure HTTP client of the FastAPI service. It never touches ChromaDB or Google AI directly.
Run:  streamlit run ui/streamlit_app.py      (API must be up: uvicorn app.main:app --port 8000)
"""

from __future__ import annotations

import os

import httpx
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
FILES_FIELD = "files"          # multipart field name expected by POST /ingest
QUERY_TIMEOUT = 90.0
INGEST_TIMEOUT = 900.0
AVATAR = "🌳"

EXAMPLES = [
    "¿Cuál es la habilidad oculta de Bulbasaur?",
    "¿En qué Pokémon puede evolucionar Eevee?",
    "¿Qué significa el nombre de Miraidon?",
    "¿Cuántas copas de Pokémon TCG ganó Ash en el anime?",
]

st.set_page_config(page_title="Profesor Ceiba", page_icon=AVATAR, layout="wide")


# ───────────────────────────── HTTP helpers ─────────────────────────────

class ApiError(Exception):
    pass


def _detail(resp: httpx.Response) -> str:
    try:
        detail = resp.json().get("detail", resp.text)
    except Exception:
        return resp.text[:300]
    if isinstance(detail, list):                      # FastAPI validation errors
        return "; ".join(str(d.get("msg", d)) if isinstance(d, dict) else str(d) for d in detail)
    return str(detail)


def call(method: str, path: str, timeout: float = 30.0, **kw) -> dict:
    try:
        resp = httpx.request(method, f"{API_URL}{path}", timeout=timeout, **kw)
    except httpx.ConnectError:
        raise ApiError(f"No se puede conectar con la API en {API_URL}. "
                       "¿Está corriendo `uvicorn app.main:app --port 8000`?")
    except httpx.TimeoutException:
        raise ApiError("La API tardó demasiado en responder. Intenta de nuevo.")
    except httpx.HTTPError as exc:
        raise ApiError(f"Error de red: {exc}")
    if resp.status_code >= 400:
        raise ApiError(f"[{resp.status_code}] {_detail(resp)}")
    return resp.json()


@st.cache_data(ttl=5, show_spinner=False)
def get_health() -> dict:
    try:
        return {"ok": True, "data": call("GET", "/health", timeout=3.0)}
    except ApiError as exc:
        return {"ok": False, "error": str(exc)}


# ───────────────────────────── rendering ─────────────────────────────

def reason_text(reason: str | None, data: dict, health: dict) -> str:
    best = data.get("best_score")
    min_score = (health.get("data") or {}).get("min_score")
    if reason == "empty_index":
        return "El índice está vacío: indexa documentos desde la barra lateral."
    if reason == "low_score":
        extra = f" (mejor score {best:.3f}" + (f" < umbral {min_score})" if min_score is not None else ")") \
            if best is not None else ""
        return f"Ningún fragmento se parece lo bastante a la pregunta{extra}."
    if reason == "model_no_evidence":
        return "Se recuperaron fragmentos, pero el modelo determinó que no responden la pregunta."
    return "Sin evidencia suficiente."


def render_assistant(data: dict, health: dict) -> None:
    abstained = bool(data.get("abstained"))
    st.markdown(data.get("answer", ""))

    if abstained:
        st.caption(f"Abstención · {reason_text(data.get('reason'), data, health)}")
    elif data.get("best_score") is not None:
        st.caption(f"Mejor score de similitud: {data['best_score']:.3f}"
                   + (" · respuesta en caché" if data.get("cached") else ""))

    citations = data.get("citations") or []
    retrieved = data.get("retrieved") or []

    if citations and not abstained:
        st.markdown("**Citas**")
        for c in citations:
            label = f"[{c['n']}] {c.get('title', '')} · {c.get('section', '')} — score {c.get('score', 0):.3f}"
            with st.expander(label, expanded=True):
                st.caption(f"fuente: {c.get('source', '?')} · id: {c.get('id', '?')}")
                st.progress(min(max(float(c.get("score", 0)), 0.0), 1.0))
                st.write(c.get("text", ""))

    if retrieved:
        label = (f"Fragmentos más cercanos ({len(retrieved)})" if abstained
                 else f"Todos los fragmentos recuperados ({len(retrieved)})")
        with st.expander(label, expanded=abstained):
            st.dataframe(
                [{"n": r.get("n"), "Pokémon": r.get("title"), "Sección": r.get("section"),
                  "Score": round(float(r.get("score", 0)), 3), "Citado": "✔" if r.get("cited") else ""}
                 for r in retrieved],
                hide_index=True,
            )


def render_message(msg: dict, health: dict) -> None:
    if msg["role"] == "user":
        with st.chat_message("user"):
            st.markdown(msg["content"])
    else:
        with st.chat_message("assistant", avatar=AVATAR):
            if msg.get("error"):
                st.error(msg["content"])
            else:
                render_assistant(msg["data"], health)


# ───────────────────────────── sidebar ─────────────────────────────

def sidebar(health: dict) -> int:
    with st.sidebar:
        st.title(f"{AVATAR} Profesor Ceiba")
        st.caption("Asistente RAG sobre Pokémon (WikiDex)")

        st.subheader("Estado")
        if not health["ok"]:
            st.error(health["error"])
        else:
            h = health["data"]
            chroma = h.get("chroma") or {}
            st.success("API conectada")
            if not h.get("google_key"):
                st.warning("Falta GOOGLE_API_KEY en el servidor (.env). Las consultas fallarán.")
            if not chroma.get("ok", True):
                st.error("ChromaDB no está accesible.")
            elif not chroma.get("chunks"):
                st.info("El índice está vacío. Carga documentos para empezar.")
            else:
                st.metric("Fragmentos indexados", f"{chroma['chunks']:,}")
            st.caption(f"Generación: `{h.get('gen_model', '?')}` · umbral de abstención: {h.get('min_score', '?')}")
        if st.button("Actualizar estado"):
            get_health.clear()
            st.rerun()

        st.subheader("Consulta")
        top_k = st.slider("Fragmentos a recuperar (top-k)", 1, 10, 5)
        if st.button("Limpiar conversación"):
            st.session_state.history = []
            st.rerun()

        with st.expander("📥 Cargar documentos", expanded=False):
            st.caption("Archivos .md o .txt. Cada texto se incrusta con Google AI y se guarda en ChromaDB.")
            uploads = st.file_uploader("Documentos", type=["md", "txt"], accept_multiple_files=True,
                                       label_visibility="collapsed")
            if st.button("Indexar", disabled=not uploads or not health["ok"]):
                files = [(FILES_FIELD, (f.name, f.getvalue(), "text/plain")) for f in uploads]
                with st.spinner("Indexando… (puede tardar unos segundos por archivo)"):
                    try:
                        res = call("POST", "/ingest", timeout=INGEST_TIMEOUT, files=files, data={"wait": "true"})
                    except ApiError as exc:
                        st.error(str(exc))
                    else:
                        get_health.clear()
                        st.success(res.get("message") or "Indexación completa.")
                        st.write(f"Documentos: {res.get('documents', '?')} · "
                                 f"fragmentos nuevos: {res.get('chunks_indexed', '?')} · "
                                 f"omitidos (ya existían): {res.get('chunks_skipped', '?')}")

        st.divider()
        st.caption("Contenido derivado de [WikiDex](https://www.wikidex.net/wiki/WikiDex:Copyrights), "
                   "licencia CC BY-SA 3.0.")
    return top_k


# ───────────────────────────── main ─────────────────────────────

def main() -> None:
    st.session_state.setdefault("history", [])
    st.session_state.setdefault("pending", None)

    health = get_health()
    top_k = sidebar(health)

    st.title(f"{AVATAR} Profesor Ceiba")
    if not health["ok"]:
        st.error("La API no responde, así que no puedo consultar nada por ahora. "
                 "Levántala y pulsa «Actualizar estado» en la barra lateral.")

    for msg in st.session_state.history:
        render_message(msg, health)

    if not st.session_state.history:
        st.write("Pregúntame sobre los Pokémon: tipos, evoluciones, habilidades, movimientos, estadísticas…")
        cols = st.columns(2)
        for i, ex in enumerate(EXAMPLES):
            if cols[i % 2].button(ex, key=f"ex{i}", disabled=not health["ok"]):
                st.session_state.pending = ex
                st.rerun()

    question = st.chat_input("Escribe tu pregunta…", disabled=not health["ok"])
    if st.session_state.pending:
        question, st.session_state.pending = st.session_state.pending, None

    if question is None:
        return
    if not question.strip():
        st.warning("Escribe una pregunta antes de enviar.")
        return

    prior = [{"role": m["role"], "content": m["content"] if m["role"] == "user" else m["data"]["answer"]}
             for m in st.session_state.history if m["role"] == "user" or not m.get("error")][-6:]

    user_msg = {"role": "user", "content": question.strip()}
    st.session_state.history.append(user_msg)
    render_message(user_msg, health)

    with st.chat_message("assistant", avatar=AVATAR):
        with st.spinner("Consultando…"):
            try:
                data = call("POST", "/query", timeout=QUERY_TIMEOUT,
                            json={"question": question.strip(), "top_k": top_k, "history": prior})
                msg = {"role": "assistant", "data": data}
            except ApiError as exc:
                msg = {"role": "assistant", "error": True, "content": str(exc)}
        if msg.get("error"):
            st.error(msg["content"])
        else:
            render_assistant(msg["data"], health)
    st.session_state.history.append(msg)


main()
