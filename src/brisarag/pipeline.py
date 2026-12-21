"""Consulta completa: recuperación → (umbral) → generación con fuentes o rechazo."""
from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass, field

from . import tracing
from .config import Settings
from .llm import Embedder, Generator, LLMError, Usage
from .prompts import ABSTAIN_MARK, ABSTAIN_TEXT, build_user_message, system_prompt
from .retrieve import Hit, search

# Admite citas simples [cdb-01] y agrupadas [cdb-09, cdb-07] (visto en la ejecución real, t14).
_CITE_GROUP = re.compile(r"\[\s*(cdb-\d{2}(?:\s*[,;]\s*cdb-\d{2})*)\s*\]")
_CITE_ID = re.compile(r"cdb-\d{2}")


@dataclass
class Answer:
    question: str
    answer: str
    abstained: bool
    abstain_reason: str | None
    sources: list[str]
    invalid_citations: list[str]
    retrieved: list[dict]
    contexts: list[str]
    latency_s: float
    gen_usage: dict
    embed_usage: dict
    cost_usd: float
    error: str | None = None
    trace_id: str | None = None
    meta: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return asdict(self)


def cost(cfg: Settings, gen: Usage, emb: Usage) -> float:
    return round(gen.input_tokens / 1e6 * cfg.price_gen_in + gen.output_tokens / 1e6 * cfg.price_gen_out
                 + emb.input_tokens / 1e6 * cfg.price_embed_in, 8)


def parse_response(text: str, retrieved_docs: list[str]) -> tuple[bool, list[str], list[str]]:
    """Devuelve (abstención, fuentes válidas, citas inválidas)."""
    if ABSTAIN_MARK in text or not text.strip():
        return True, [], []
    cited = list(dict.fromkeys(i for g in _CITE_GROUP.findall(text) for i in _CITE_ID.findall(g)))
    valid = [c for c in cited if c in retrieved_docs]
    invalid = [c for c in cited if c not in retrieved_docs]
    return False, valid, invalid


def answer(question: str, conn, cfg: Settings, embedder: Embedder, generator: Generator,
           index_name: str | None = None, session_id: str | None = None, tags: list[str] | None = None) -> Answer:
    index = index_name or cfg.index_name
    t0 = time.perf_counter()
    gen_usage, emb_usage = Usage(), Usage()
    with tracing.trace_attributes("rag-query", session_id=session_id, tags=tags), \
            tracing.observation("rag-query", input={"question": question},
                                metadata={"index": index, "prompt_version": cfg.prompt_version,
                                          "gen_model": cfg.gen_model, "embed_model": cfg.embed_model}) as root:
        trace_id = tracing.current_trace_id()
        hits: list[Hit] = []
        error = None
        try:
            with tracing.observation("retrieval", as_type="retriever", input={"query": question, "k": cfg.top_k}) as r:
                with tracing.observation("query-embedding", as_type="embedding", model=cfg.embed_model,
                                         input=question) as e:
                    hits, u = search(conn, index, embedder, question, cfg.top_k)
                    e.update(usage_details={"input": u.input_tokens},
                             cost_details={"input": u.input_tokens / 1e6 * cfg.price_embed_in})
                emb_usage.add(u)
                r.update(output=[{"doc_id": h.doc_id, "chunk": h.chunk_index, "score": round(h.score, 4)} for h in hits])
        except (LLMError, ValueError) as exc:
            error = f"retrieval: {exc}"
        docs = [h.doc_id for h in hits]
        best = max((h.score for h in hits), default=0.0)
        if error:
            text, abstained, reason, sources, invalid = ABSTAIN_TEXT, True, "error", [], []
        elif not hits or best < cfg.min_similarity:
            text, abstained, reason, sources, invalid = ABSTAIN_TEXT, True, "umbral", [], []
        else:
            user = build_user_message(question, [(h.doc_id, h.content) for h in hits])
            try:
                with tracing.observation("generation", as_type="generation", model=cfg.gen_model,
                                         input=[{"role": "system", "content": system_prompt(cfg.prompt_version)},
                                                {"role": "user", "content": user}],
                                         model_parameters={"temperature": cfg.temperature}) as g:
                    comp = generator.complete(system_prompt(cfg.prompt_version), user)
                    gen_usage.add(comp.usage)
                    g.update(output=comp.text,
                             usage_details={"input": comp.usage.input_tokens, "output": comp.usage.output_tokens},
                             cost_details={"input": comp.usage.input_tokens / 1e6 * cfg.price_gen_in,
                                           "output": comp.usage.output_tokens / 1e6 * cfg.price_gen_out})
                abstained, sources, invalid = parse_response(comp.text, docs)
                text = ABSTAIN_TEXT if abstained else comp.text.strip()
                reason = "modelo" if abstained else None
            except LLMError as exc:
                error = f"generation: {exc}"
                text, abstained, reason, sources, invalid = ABSTAIN_TEXT, True, "error", [], []
        latency = time.perf_counter() - t0
        total_cost = cost(cfg, gen_usage, emb_usage)
        root.update(output={"answer": text, "sources": sources, "abstained": abstained},
                    metadata={"latency_s": round(latency, 3), "cost_usd": total_cost, "best_score": round(best, 4),
                              "invalid_citations": invalid, "error": error})
    return Answer(question=question, answer=text, abstained=abstained, abstain_reason=reason, sources=sources,
                  invalid_citations=invalid,
                  retrieved=[{"doc_id": h.doc_id, "chunk_index": h.chunk_index, "score": h.score} for h in hits],
                  contexts=[h.content for h in hits], latency_s=latency,
                  gen_usage=gen_usage.__dict__, embed_usage=emb_usage.__dict__, cost_usd=total_cost,
                  error=error, trace_id=trace_id, meta={"index": index, "prompt_version": cfg.prompt_version})
