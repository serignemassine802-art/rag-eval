"""Clientes de modelos (API compatible con OpenAI; por defecto el endpoint de Gemini).

Se definen interfaces mínimas (`Embedder`, `Generator`) para poder sustituirlas por
dobles de prueba en los tests sin red.
"""
from __future__ import annotations

import os
import random
import threading
import time
from dataclasses import dataclass, field
from typing import Protocol

from .config import Settings


class LLMError(RuntimeError):
    """Error del proveedor tras agotar reintentos (o no reintentable)."""


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0

    def add(self, other: "Usage") -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens


@dataclass
class Completion:
    text: str
    usage: Usage = field(default_factory=Usage)
    model: str = ""


class Embedder(Protocol):
    model: str

    def embed(self, texts: list[str], kind: str = "document") -> tuple[list[list[float]], Usage]: ...


class Generator(Protocol):
    model: str

    def complete(self, system: str, user: str) -> Completion: ...


class RateLimiter:
    """Limita las peticiones por minuto (la capa gratuita tiene RPM bajos)."""

    def __init__(self, rpm: int):
        self.interval = 60.0 / rpm if rpm > 0 else 0.0
        self._next = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        if not self.interval:
            return
        with self._lock:
            now = time.monotonic()
            sleep = self._next - now
            self._next = max(now, self._next) + self.interval
        if sleep > 0:
            time.sleep(sleep)


RETRYABLE = ("429", "500", "502", "503", "504", "rate", "unavailable", "overloaded", "timeout", "high demand", "resource_exhausted")


def with_retries(fn, max_retries: int, sleep=time.sleep):
    """Reintenta errores transitorios (429/5xx) con espera exponencial; el resto falla ya."""
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            text = f"{type(exc).__name__}: {exc}".lower()
            if attempt >= max_retries or not any(s in text for s in RETRYABLE):
                raise LLMError(str(exc)[:500]) from exc
            sleep(min(60.0, 2 ** attempt * 2 + random.random()))
    raise LLMError("unreachable")  # pragma: no cover


class OpenAICompatEmbedder:
    def __init__(self, cfg: Settings, model: str | None = None, limiter: RateLimiter | None = None):
        from openai import OpenAI

        self.cfg = cfg
        self.model = model or cfg.embed_model
        self.client = OpenAI(api_key=os.getenv("GOOGLE_API_KEY") or os.getenv("OPENAI_API_KEY") or "missing",
                             base_url=cfg.llm_base_url, max_retries=0, timeout=60)
        self.limiter = limiter or RateLimiter(cfg.rpm)

    def embed(self, texts: list[str], kind: str = "document") -> tuple[list[list[float]], Usage]:
        vectors: list[list[float]] = []
        usage = Usage()
        for i in range(0, len(texts), 50):
            batch = texts[i:i + 50]
            self.limiter.wait()
            try:
                resp = with_retries(lambda: self.client.embeddings.create(model=self.model, input=batch,
                                                                          dimensions=self.cfg.embed_dim),
                                    self.cfg.max_retries)
                got = [d.embedding for d in resp.data]
            except LLMError as exc:
                if "dimension" not in str(exc).lower():
                    raise
                # El endpoint no admite `dimensions`: se pide el vector completo y se recorta
                # (gemini-embedding-001 está entrenado con Matryoshka) y se renormaliza.
                resp = with_retries(lambda: self.client.embeddings.create(model=self.model, input=batch),
                                    self.cfg.max_retries)
                got = [_truncate(d.embedding, self.cfg.embed_dim) for d in resp.data]
            vectors += got
            if getattr(resp, "usage", None):
                usage.input_tokens += int(resp.usage.prompt_tokens or 0)
        for v in vectors:
            if len(v) != self.cfg.embed_dim:
                raise LLMError(f"Dimensión inesperada {len(v)} (EMBED_DIM={self.cfg.embed_dim})")
        return vectors, usage


def _truncate(v: list[float], dim: int) -> list[float]:
    v = v[:dim]
    n = sum(x * x for x in v) ** 0.5 or 1.0
    return [x / n for x in v]


def usage_from(u) -> Usage:
    """Tokens de entrada y salida. En Gemini 3 los tokens de razonamiento se facturan como salida
    y no siempre vienen en completion_tokens: salida = total - entrada (si hay total)."""
    if u is None:
        return Usage()
    p = int(getattr(u, "prompt_tokens", 0) or 0)
    c = int(getattr(u, "completion_tokens", 0) or 0)
    t = int(getattr(u, "total_tokens", 0) or 0)
    return Usage(p, max(c, t - p) if t else c)


class OpenAICompatGenerator:
    def __init__(self, cfg: Settings, model: str | None = None, limiter: RateLimiter | None = None):
        from openai import OpenAI

        self.cfg = cfg
        self.model = model or cfg.gen_model
        self.client = OpenAI(api_key=os.getenv("GOOGLE_API_KEY") or os.getenv("OPENAI_API_KEY") or "missing",
                             base_url=cfg.llm_base_url, max_retries=0, timeout=90)
        self.limiter = limiter or RateLimiter(cfg.rpm)

    def complete(self, system: str, user: str) -> Completion:
        self.limiter.wait()
        resp = with_retries(lambda: self.client.chat.completions.create(
            model=self.model, temperature=self.cfg.temperature,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}]),
            self.cfg.max_retries)
        text = (resp.choices[0].message.content or "") if resp.choices else ""
        usage = usage_from(getattr(resp, "usage", None))
        return Completion(text=text, usage=usage, model=getattr(resp, "model", None) or self.model)
