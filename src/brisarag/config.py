"""Configuración por variables de entorno y registro de versiones.

Todos los modelos (generación, embeddings, evaluación) se eligen por entorno y se
registran junto con las versiones de las librerías en cada ejecución.
"""
from __future__ import annotations

import os
import platform
import subprocess
from dataclasses import asdict, dataclass, field
from importlib import metadata
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

ROOT = Path(__file__).resolve().parents[2]
GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


def _int(name: str, default: int) -> int:
    v = os.getenv(name, "")
    return int(v) if v.strip() else default


def _float(name: str, default: float) -> float:
    v = os.getenv(name, "")
    return float(v) if v.strip() else default


@dataclass(frozen=True)
class Settings:
    database_url: str = field(default_factory=lambda: os.getenv("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/rag"))
    # Modelos (por entorno). Por defecto, modelos de Gemini con capa gratuita.
    gen_model: str = field(default_factory=lambda: os.getenv("GEN_MODEL", "gemini-3.1-flash-lite"))
    embed_model: str = field(default_factory=lambda: os.getenv("EMBED_MODEL", "gemini-embedding-001"))
    embed_dim: int = field(default_factory=lambda: _int("EMBED_DIM", 768))
    eval_model: str = field(default_factory=lambda: os.getenv("EVAL_MODEL", "gemini-3-flash-preview"))
    eval_embed_model: str = field(default_factory=lambda: os.getenv("EVAL_EMBED_MODEL", "gemini-embedding-001"))
    llm_base_url: str = field(default_factory=lambda: os.getenv("LLM_BASE_URL", GEMINI_OPENAI_BASE_URL))
    # RAG
    chunk_size: int = field(default_factory=lambda: _int("CHUNK_SIZE", 300))
    chunk_overlap: int = field(default_factory=lambda: _int("CHUNK_OVERLAP", 50))
    top_k: int = field(default_factory=lambda: _int("TOP_K", 5))
    min_similarity: float = field(default_factory=lambda: _float("MIN_SIMILARITY", 0.0))
    prompt_version: str = field(default_factory=lambda: os.getenv("PROMPT_VERSION", "v1"))
    temperature: float = field(default_factory=lambda: _float("TEMPERATURE", 0.0))
    # Límite de peticiones por minuto (capa gratuita) y reintentos
    rpm: int = field(default_factory=lambda: _int("LLM_RPM", 8))
    max_retries: int = field(default_factory=lambda: _int("LLM_MAX_RETRIES", 5))
    # Precios en USD por millón de tokens (tarifa de pago de Gemini, para coste equivalente;
    # en la capa gratuita el coste real es 0). Fuente: ai.google.dev/gemini-api/docs/pricing.
    price_gen_in: float = field(default_factory=lambda: _float("PRICE_GEN_INPUT_PER_M", 0.25))
    price_gen_out: float = field(default_factory=lambda: _float("PRICE_GEN_OUTPUT_PER_M", 1.50))
    price_embed_in: float = field(default_factory=lambda: _float("PRICE_EMBED_INPUT_PER_M", 0.15))
    price_eval_in: float = field(default_factory=lambda: _float("PRICE_EVAL_INPUT_PER_M", 0.50))
    price_eval_out: float = field(default_factory=lambda: _float("PRICE_EVAL_OUTPUT_PER_M", 3.00))
    raw_dir: Path = field(default_factory=lambda: Path(os.getenv("RAW_DIR", ROOT / "data" / "raw")))

    @property
    def index_name(self) -> str:
        """Nombre del índice: cada configuración de fragmentación tiene el suyo."""
        return f"cs{self.chunk_size}_ov{self.chunk_overlap}_{self.embed_model}_{self.embed_dim}".replace("-", "_").replace(".", "_")

    def as_dict(self) -> dict:
        d = asdict(self)
        d["raw_dir"] = str(self.raw_dir)
        d["database_url"] = _redact(self.database_url)
        d["index_name"] = self.index_name
        return d


def _redact(url: str) -> str:
    if "@" in url and "://" in url:
        scheme, rest = url.split("://", 1)
        return f"{scheme}://***@{rest.split('@', 1)[1]}"
    return url


def versions() -> dict:
    """Versiones de modelos, librerías y código para registrar con cada ejecución."""
    pkgs = {}
    for p in ("openai", "psycopg", "pgvector", "langfuse", "ragas", "langchain-community"):
        try:
            pkgs[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pkgs[p] = None
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=5).stdout.strip() or None
    except Exception:  # noqa: BLE001
        sha = os.getenv("GITHUB_SHA", "")[:7] or None
    return {"python": platform.python_version(), "packages": pkgs, "git_sha": sha or os.getenv("GITHUB_SHA", "")[:7] or None}
