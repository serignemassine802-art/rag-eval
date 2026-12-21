"""Trazas en Langfuse (opcional): respuesta, fuentes, métricas, latencia, tokens y coste.

Si no hay claves LANGFUSE_*, todas las funciones son no-ops y el RAG funciona igual.
El consumo del evaluador se registra en trazas separadas (nombre `ragas-evaluator`).
"""
from __future__ import annotations

import logging
import os
from contextlib import contextmanager

log = logging.getLogger("brisarag.tracing")
_client = None


def enabled() -> bool:
    return bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))


def client():
    global _client
    if _client is None and enabled():
        try:
            from langfuse import get_client

            _client = get_client()
        except Exception as exc:  # noqa: BLE001
            log.warning("Langfuse no disponible: %s", exc)
    return _client


class _Null:
    trace_id = None

    def update(self, **_):
        return None

    def update_trace(self, **_):
        return None


@contextmanager
def observation(name: str, as_type: str = "span", **kwargs):
    lf = client()
    if lf is None:
        yield _Null()
        return
    with lf.start_as_current_observation(name=name, as_type=as_type, **kwargs) as obs:
        yield obs


@contextmanager
def trace_attributes(trace_name: str, session_id: str | None = None, tags: list[str] | None = None,
                     metadata: dict | None = None):
    """Nombre, sesión y etiquetas de la traza (p. ej. separar `rag-query` de `ragas-evaluator`)."""
    if client() is None:
        yield
        return
    from langfuse import propagate_attributes

    md = {k: str(v)[:200] for k, v in (metadata or {}).items()}
    with propagate_attributes(trace_name=trace_name, session_id=session_id, tags=tags or [], metadata=md):
        yield


def current_trace_id() -> str | None:
    lf = client()
    return lf.get_current_trace_id() if lf else None


def score(trace_id: str | None, name: str, value: float, comment: str | None = None) -> None:
    lf = client()
    if lf is None or trace_id is None or value is None:
        return
    try:
        lf.create_score(trace_id=trace_id, name=name, value=float(value), comment=comment)
    except Exception as exc:  # noqa: BLE001
        log.warning("No se pudo registrar la puntuación %s: %s", name, exc)


def flush() -> None:
    lf = client()
    if lf is not None:
        lf.flush()
