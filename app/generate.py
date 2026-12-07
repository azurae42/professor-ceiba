"""generate.py — Gemini writes the answer from the numbered evidence, or abstains.

The whole instruction goes in ONE user message (no system_instruction) so it works the same
with Gemini and Gemma models. Cost controls: low temperature, capped output, minimal thinking.
"""

from __future__ import annotations

import re
import time

from google import genai
from google.genai import errors, types

from . import config
from .store import Hit

NO_EVIDENCE_TOKEN = "NO_EVIDENCIA"
ABSTAIN_MESSAGE = ("No tengo evidencia suficiente en los documentos indexados para responder esa "
                   "pregunta, así que prefiero no inventar una respuesta.")

PROMPT = """Eres un asistente que responde preguntas sobre Pokémon usando ÚNICAMENTE la evidencia numerada de abajo.

Reglas:
1. Responde siempre en español, de forma clara y breve.
2. Cada afirmación debe terminar con la cita del fragmento que la respalda, con el formato [n] (por ejemplo [1] o [2][3]).
3. Usa solo la información de la evidencia. No uses conocimiento propio, ni siquiera si crees saber la respuesta.
4. Si la evidencia NO contiene la respuesta, responde exactamente {token} y nada más.
5. No cites fragmentos que no hayas usado.

EVIDENCIA:
{evidence}

PREGUNTA: {question}

RESPUESTA:"""


class GenerationError(RuntimeError):
    pass


def build_prompt(question: str, hits: list[Hit]) -> str:
    evidence = "\n\n".join(f"[{i}] (fuente: {h.source})\n{h.text}" for i, h in enumerate(hits, 1))
    return PROMPT.format(token=NO_EVIDENCE_TOKEN, evidence=evidence, question=question.strip())


def cited_numbers(answer: str) -> set[int]:
    nums: set[int] = set()
    for group in re.findall(r"\[([\d,\s]+)\]", answer):
        nums.update(int(x) for x in re.findall(r"\d+", group))
    return nums


class Generator:
    def __init__(self, api_key: str | None = None, model: str | None = None):
        key = api_key or config.GOOGLE_API_KEY
        if not key:
            raise GenerationError("GOOGLE_API_KEY is missing (put it in .env)")
        self.client = genai.Client(api_key=key)
        self.model = model or config.GEN_MODEL
        self._thinking_ok = True

    def _config(self) -> types.GenerateContentConfig:
        kw = dict(temperature=0.2, max_output_tokens=config.MAX_OUTPUT_TOKENS)
        if self._thinking_ok:
            try:
                kw["thinking_config"] = types.ThinkingConfig(thinking_level="minimal")
            except Exception:
                self._thinking_ok = False
        return types.GenerateContentConfig(**kw)

    def answer(self, question: str, hits: list[Hit]) -> tuple[str, bool]:
        """Returns (answer_text, abstained)."""
        prompt = build_prompt(question, hits)
        delay = 5.0
        for attempt in range(4):
            try:
                resp = self.client.models.generate_content(model=self.model, contents=prompt, config=self._config())
                text = (resp.text or "").strip()
                break
            except errors.APIError as exc:
                code, msg = getattr(exc, "code", None), str(exc)
                if code == 400 and self._thinking_ok and "think" in msg.lower():
                    self._thinking_ok = False          # this model rejects the thinking setting: retry without it
                    continue
                if code in (429, 500, 502, 503, 504) and attempt < 3:
                    time.sleep(delay)
                    delay *= 2
                    continue
                raise GenerationError(f"HTTP {code}: {msg[:300]}") from exc
        else:
            raise GenerationError("generation failed after retries")

        if not text or NO_EVIDENCE_TOKEN in text:
            return ABSTAIN_MESSAGE, True
        return text, False
