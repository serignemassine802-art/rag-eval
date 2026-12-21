from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import re
from pathlib import Path

import pytest

from brisarag.config import ROOT, Settings
from brisarag.llm import Completion, LLMError, Usage

DATA = ROOT / "data"


class FakeEmbedder:
    """Bolsa de palabras con hashing: determinista y sin red."""

    model = "fake-embed"

    def __init__(self, dim: int = 64):
        self.dim = dim
        self.calls = 0

    def embed(self, texts, kind="document"):
        self.calls += 1
        out = []
        for t in texts:
            v = [0.0] * self.dim
            for w in re.findall(r"\w{3,}", t.lower()):
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1.0
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / n for x in v])
        return out, Usage(sum(len(t.split()) for t in texts), 0)


class ScriptedGenerator:
    """Devuelve respuestas guionizadas o lanza las excepciones indicadas, en orden."""

    model = "fake-gen"

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def complete(self, system, user):
        self.calls.append((system, user))
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return Completion(text=r, usage=Usage(100, 20), model=self.model)


@pytest.fixture
def cfg(tmp_path) -> Settings:
    url = os.getenv("TEST_DATABASE_URL", "")
    return dataclasses.replace(Settings(), database_url=url, embed_dim=64, chunk_size=300, chunk_overlap=50,
                               rpm=0, min_similarity=0.0, raw_dir=DATA / "raw")


@pytest.fixture
def conn(cfg):
    if not cfg.database_url:
        pytest.skip("TEST_DATABASE_URL no definido (PostgreSQL + pgvector)")
    from brisarag.db import connect, reset

    try:
        c = connect(cfg.database_url)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"PostgreSQL no disponible: {exc}")
    reset(c)
    yield c
    c.close()


@pytest.fixture
def embedder():
    return FakeEmbedder()


def load(name):
    return [json.loads(l) for l in (DATA / "eval" / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
