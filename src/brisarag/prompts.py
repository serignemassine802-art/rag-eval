"""Prompts versionados. La versión se elige en validación (PROMPT_VERSION) y se registra."""
from __future__ import annotations

ABSTAIN_MARK = "NO_HAY_EVIDENCIA"
ABSTAIN_TEXT = "No tengo información suficiente en los documentos del club para responder a esa pregunta."

PROMPTS: dict[str, str] = {
    "v1": (
        "Eres el asistente documental del Club Deportivo Brisamar. Responde en español usando SOLO "
        "la información de los fragmentos proporcionados.\n"
        "Reglas:\n"
        "1. Cada afirmación debe ir seguida de la fuente entre corchetes con el id del documento, p. ej. [cdb-03].\n"
        "2. Si los fragmentos no contienen la respuesta, responde exactamente: " + ABSTAIN_MARK + "\n"
        "3. No uses conocimiento externo ni inventes datos. Sé breve (1-3 frases)."
    ),
    "v2": (
        "Eres un asistente que responde preguntas sobre el Club Deportivo Brisamar.\n"
        "Lee los fragmentos y responde de forma breve en español. Indica al final las fuentes usadas con su id "
        "entre corchetes, por ejemplo [cdb-01]. Si la información no está en los fragmentos, escribe "
        + ABSTAIN_MARK + " y nada más."
    ),
}


def build_user_message(question: str, contexts: list[tuple[str, str]]) -> str:
    """contexts: lista de (doc_id, texto)."""
    blocks = "\n\n".join(f"[{doc_id}]\n{text}" for doc_id, text in contexts)
    return f"Fragmentos:\n{blocks}\n\nPregunta: {question}"


def system_prompt(version: str) -> str:
    if version not in PROMPTS:
        raise ValueError(f"PROMPT_VERSION desconocida: {version}. Opciones: {sorted(PROMPTS)}")
    return PROMPTS[version]
