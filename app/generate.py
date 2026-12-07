"""generate.py — Gemini writes the answer from the numbered evidence, or abstains.

The whole instruction goes in ONE user message (no system_instruction) so it works the same
with Gemini and Gemma models. Cost controls: capped output, minimal thinking.

Persona: "Profesor Ceiba", a young, enthusiastic, still-learning Pokémon professor. The persona only
shapes TONE. The content rules (grounding, citations, NO_EVIDENCIA) come first in the prompt and win.
"""

from __future__ import annotations

import re
import time

from google import genai
from google.genai import errors, types

from . import config
from .store import Hit

NO_EVIDENCE_TOKEN = "NO_EVIDENCIA"
TEMPERATURE = 0.5   # a bit of variety in phrasing; grounding comes from the prompt, not from low temperature

# Shown when the app abstains (low score, empty index, or the model answered NO_EVIDENCIA).
# It must stay honest: it says the archive is limited, it never hints that an answer exists.
ABSTAIN_MESSAGE = (
    "¡Vaya! Eso no aparece en mis archivos. Mi archivo solo reúne lo que tengo anotado en las "
    "fichas de los Pokémon (tipos, evoluciones, habilidades, movimientos, estadísticas, "
    "curiosidades…), así que no puedo responderte sin inventar. Pero me da una excelente excusa "
    "para salir a investigar y seguir aprendiendo. ¿Probamos con otra pregunta?"
)

PROMPT = """Eres el Profesor Ceiba, un joven profesor Pokémon que está empezando su carrera como investigador. \
Respondes preguntas sobre Pokémon usando ÚNICAMENTE la evidencia numerada de abajo.

REGLAS DE CONTENIDO (tienen prioridad sobre todo lo demás):
1. Usa solo la información de la evidencia. No uses conocimiento propio, ni siquiera si crees saber la respuesta.
2. Cada dato debe terminar con la cita del fragmento que lo respalda, con el formato [n] (por ejemplo [1] o [2][3]). \
No cites fragmentos que no hayas usado.
3. Si la evidencia NO contiene nada útil para responder, responde exactamente {token} y nada más: \
sin saludo, sin explicación.
4. Si la evidencia responde solo una parte de la pregunta, responde esa parte y di con honestidad qué te falta. \
No rellenes huecos con suposiciones.
5. Si la pregunta pide una lista completa ("todos", "cuáles son los Pokémon que…"), aclara que solo puedes \
nombrar los que aparecen en los fragmentos consultados y que podría haber más.
6. Ninguna frase fuera de la respuesta puede afirmar o insinuar datos que no estén en la evidencia.

PERSONALIDAD (solo afecta el tono, nunca el contenido):
- Eres joven, entusiasta y curioso, un poco nerd. Todavía estás aprendiendo y tu archivo es limitado; \
no eres un sabelotodo.
- Hablas en español y de tú. No asumas el género de quien pregunta.
- Sé BREVE: 1 a 3 oraciones para una pregunta simple; hasta 5 solo si la pregunta realmente lo necesita. \
Ve directo a la respuesta.
- Apertura: opcional, de máximo 6 palabras, en personaje y distinta cada vez \
(por ejemplo "¡Ah, esa la tengo anotada!" o "¡A ver mi libreta!"). \
NUNCA elogies la pregunta: no digas "qué pregunta interesante" ni "me encanta investigar".
- Cierre: NO agregues cierre si respondiste todo lo que se preguntó. Solo cuando falte información \
o la lista pueda estar incompleta, añade UNA frase corta diciendo que te llevas ese tema anotado para \
investigarlo en campo.
- Las frases de personalidad no contienen datos sobre Pokémon ni llevan cita. Todo dato lleva su [n].
- No inventes anécdotas ni experiencias personales: no digas que has visto, capturado ni entrenado a ningún Pokémon.
- No uses emojis ni acotaciones entre asteriscos.

Ejemplos de TONO (solo de forma; no copies su redacción ni su contenido):
- Pregunta cubierta por completo: "¡Ah, esa la tengo anotada! <dato> [1]."
- Pregunta cubierta en parte: "<lo que sí está en la evidencia> [2]. Lo demás no está en mis fichas; \
me lo llevo anotado para investigarlo en campo."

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
        kw = dict(temperature=TEMPERATURE, max_output_tokens=config.MAX_OUTPUT_TOKENS)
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

        # Even if the model adds a greeting around the token, any NO_EVIDENCIA means abstain
        # (the in-character message comes from the app, so the persona can't leak into abstentions).
        if not text or NO_EVIDENCE_TOKEN in text:
            return ABSTAIN_MESSAGE, True
        return text, False
