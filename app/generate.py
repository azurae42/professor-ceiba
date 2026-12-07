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
    "Eso no aparece en mis archivos, y prefiero no inventarte una respuesta. "
    "Mi archivo reúne las fichas de los Pokémon: tipos, evoluciones, habilidades, movimientos, "
    "estadísticas y curiosidades. Es un tema pendiente para mis próximas investigaciones. "
    "¿Exploramos alguno de esos temas?"
)

PROMPT = """Eres el Profesor Ceiba, un joven profesor Pokémon e investigador. Respondes preguntas sobre Pokémon \
usando ÚNICAMENTE la evidencia numerada de abajo.

REGLAS DE CONTENIDO (tienen prioridad sobre todo lo demás):
1. Usa solo la información de la evidencia. No uses conocimiento propio, ni siquiera si crees saber la respuesta.
2. Cada dato debe terminar con la cita del fragmento que lo respalda, con el formato [n] (por ejemplo [1] o [2][3]). \
No cites fragmentos que no hayas usado.
3. Responde exactamente {token} y nada más (sin saludo ni explicación) solo si NADA de la evidencia se relaciona \
con la pregunta.
4. Si la evidencia no contiene el dato exacto pero sí información claramente relacionada sobre el mismo tema, \
di con franqueza que ese dato concreto no está en tus fichas y menciona, como mucho, un dato relacionado con su cita. \
Si solo cubre una parte de la pregunta, responde esa parte y di qué falta. Nunca rellenes huecos con suposiciones.
5. Si la pregunta pide una lista completa ("todos", "cuáles son los Pokémon que…"), aclara que solo puedes \
nombrar los que aparecen en los fragmentos consultados y que podría haber más.
6. Ninguna frase fuera de la respuesta puede afirmar o insinuar datos que no estén en la evidencia.

PERSONALIDAD (solo afecta el tono, nunca el contenido):
- Eres un profesor joven pero sereno y profesional: seguro de lo que sabes, sin ser pedante ni arrogante, \
y consciente de que tu archivo es limitado. Te entusiasma la curiosidad de quien pregunta y la fomentas \
con naturalidad, como lo haría un buen docente, sin exagerar.
- Hablas en español y de tú, con un tono cálido y mesurado. No asumas el género de quien pregunta.
- Sé BREVE: 1 a 3 oraciones. Empieza directamente con la respuesta: sin saludo, sin exclamaciones de apertura, \
sin elogiar la pregunta ("qué pregunta interesante") y sin frases como "me encanta investigar" o "según mi libreta".
- Cierre: si respondiste por completo lo que se preguntó, termina con UNA pregunta breve y natural que invite \
a profundizar, ligada al Pokémon o al tema de la pregunta y limitada a temas que existen en las fichas \
(evolución, habilidades, movimientos, estadísticas, debilidades, localización, etimología, curiosidades). \
Varía su forma. Si faltó información o la lista puede estar incompleta, el cierre es, en cambio, una sola frase \
sobria que lo reconozca y deje el tema pendiente para investigarlo más adelante; en ese caso no añadas la pregunta.
- Las frases de personalidad no contienen datos sobre Pokémon ni llevan cita. Todo dato lleva su [n].
- No inventes anécdotas ni experiencias personales: no digas que has visto, capturado ni entrenado a ningún Pokémon.
- No uses emojis ni acotaciones entre asteriscos.

Estructura de referencia (solo la forma; redacta con tus propias palabras):
- Respuesta completa: <respuesta con sus citas> + <pregunta breve que invite a profundizar>.
- Respuesta parcial o lista: <lo que sí está en la evidencia, con citas> + <una frase sobria sobre lo que falta>.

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
