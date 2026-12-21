"""Búsqueda vectorial exacta por similitud coseno en pgvector."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .llm import Embedder, Usage


@dataclass
class Hit:
    doc_id: str
    chunk_index: int
    content: str
    score: float  # similitud coseno (1 - distancia)


def search(conn, index_name: str, embedder: Embedder, query: str, k: int) -> tuple[list[Hit], Usage]:
    """Devuelve los k fragmentos más similares.

    Con unas decenas de fragmentos se usa búsqueda exacta (sin índice ANN): no añade
    error de aproximación a la métrica de recuperación.
    """
    if not query.strip():
        raise ValueError("La pregunta está vacía")
    [vec], usage = embedder.embed([query], kind="query")
    rows = conn.execute(
        "SELECT doc_id, chunk_index, content, 1 - (embedding <=> %s) AS score FROM chunks "
        "WHERE index_name = %s ORDER BY embedding <=> %s, doc_id, chunk_index LIMIT %s",
        (np.array(vec, dtype=np.float32), index_name, np.array(vec, dtype=np.float32), k)).fetchall()
    return [Hit(r[0], r[1], r[2], float(r[3])) for r in rows], usage
