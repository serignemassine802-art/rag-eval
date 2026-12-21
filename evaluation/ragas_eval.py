"""Evaluación de la generación con Ragas 0.4.3, en un ENTORNO AISLADO.

Se ejecuta con el intérprete de `evaluation/.venv-ragas` (dependencias bloqueadas en
`evaluation/requirements-ragas.lock`): no importa nada del paquete `brisarag`.

    python evaluation/ragas_eval.py results/test_A

Lee `answers.jsonl` y escribe `ragas.jsonl`: una fila por respuesta con
faithfulness / answer_relevancy ({value} o {error}) y el consumo del evaluador.
Las abstenciones y los contextos vacíos NO se envían al evaluador (se marcan como no
evaluables en el resumen, nunca como acierto).
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import sys
import time
from importlib import metadata
from pathlib import Path

import httpx

GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


class UsageMeter:
    """Cuenta los tokens de TODAS las llamadas HTTP del evaluador (LLM + embeddings)."""

    def __init__(self) -> None:
        self.input_tokens = 0
        self.output_tokens = 0
        self.calls = 0

    async def hook(self, response: httpx.Response) -> None:
        try:
            await response.aread()
            usage = (response.json() or {}).get("usage") or {}
        except Exception:  # noqa: BLE001
            return
        self.calls += 1
        p = int(usage.get("prompt_tokens") or 0)
        c = int(usage.get("completion_tokens") or 0)
        t = int(usage.get("total_tokens") or 0)
        self.input_tokens += p
        # Gemini 3: el razonamiento se factura como salida → salida = total - entrada
        self.output_tokens += max(c, t - p) if t else c

    def snapshot(self) -> tuple[int, int, int]:
        return self.input_tokens, self.output_tokens, self.calls


def build_metrics(meter: UsageMeter):
    from openai import AsyncOpenAI
    from ragas.embeddings import embedding_factory
    from ragas.llms import llm_factory
    from ragas.metrics.collections import AnswerRelevancy, Faithfulness

    client = AsyncOpenAI(
        api_key=os.getenv("GOOGLE_API_KEY") or os.getenv("OPENAI_API_KEY") or "missing",
        base_url=os.getenv("LLM_BASE_URL", GEMINI_OPENAI_BASE_URL),
        http_client=httpx.AsyncClient(timeout=120, event_hooks={"response": [meter.hook]}),
        max_retries=4,
    )
    llm = llm_factory(os.getenv("EVAL_MODEL", "gemini-3-flash-preview"), provider="openai", client=client,
                      temperature=0.0)
    emb = embedding_factory("openai", model=os.getenv("EVAL_EMBED_MODEL", "gemini-embedding-001"), client=client)
    return Faithfulness(llm=llm), AnswerRelevancy(llm=llm, embeddings=emb, strictness=int(os.getenv("RAGAS_STRICTNESS", "3")))


async def _score(metric, **kwargs) -> dict:
    """Devuelve {"value": float} o {"error": motivo}. NaN se conserva para marcarlo como no evaluable."""
    try:
        res = await metric.ascore(**kwargs)
        v = res.value
        if v is None:
            return {"error": "valor None"}
        v = float(v)
        return {"value": None if math.isnan(v) else v, **({"nan": True} if math.isnan(v) else {})}
    except Exception as exc:  # noqa: BLE001 — el error del evaluador se registra, no se oculta
        return {"error": f"{type(exc).__name__}: {str(exc)[:300]}"}


def _lf():
    if not (os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")):
        return None
    try:
        from langfuse import get_client

        return get_client()
    except Exception:  # noqa: BLE001
        return None


async def evaluate(run_dir: Path, rpm: int, price_in: float, price_out: float) -> list[dict]:
    meter = UsageMeter()
    faith, relev = build_metrics(meter)
    answers = [json.loads(l) for l in (run_dir / "answers.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    lf = _lf()
    out = []
    interval = 60.0 / rpm if rpm > 0 else 0
    for a in answers:
        row = {"id": a["id"]}
        if a["abstained"] or not a.get("contexts"):
            row["skipped"] = "abstencion" if a["abstained"] else "contexto_vacio"
            out.append(row)
            continue
        i0, o0, c0 = meter.snapshot()
        t0 = time.perf_counter()
        row["faithfulness"] = await _score(faith, user_input=a["question"], response=a["answer"],
                                           retrieved_contexts=a["contexts"])
        row["answer_relevancy"] = await _score(relev, user_input=a["question"], response=a["answer"])
        i1, o1, c1 = meter.snapshot()
        usage = {"input_tokens": i1 - i0, "output_tokens": o1 - o0, "calls": c1 - c0,
                 "cost_usd": round((i1 - i0) / 1e6 * price_in + (o1 - o0) / 1e6 * price_out, 8),
                 "latency_s": round(time.perf_counter() - t0, 3)}
        row["evaluator_usage"] = usage
        if lf is not None:
            _trace(lf, run_dir.name, a, row, usage)
        out.append(row)
        print(f"{a['id']}: faithfulness={row['faithfulness']} relevancy={row['answer_relevancy']}", flush=True)
        # Ritmo para la capa gratuita (cada muestra hace varias llamadas)
        await asyncio.sleep(max(0.0, interval * max(1, usage["calls"]) - usage["latency_s"]))
    if lf is not None:
        lf.flush()
    return out


def _trace(lf, run_name: str, a: dict, row: dict, usage: dict) -> None:
    """Consumo del evaluador en una traza SEPARADA + puntuaciones en la traza del RAG."""
    try:
        from langfuse import propagate_attributes

        with propagate_attributes(trace_name="ragas-evaluator", session_id=f"{run_name}-evaluator",
                                  tags=[run_name, "evaluator"], metadata={"question_id": a["id"]}):
            with lf.start_as_current_observation(
                    name="ragas-evaluator", as_type="generation", model=os.getenv("EVAL_MODEL", "gemini-3-flash-preview"),
                    input={"question": a["question"], "response": a["answer"]},
                    metadata={"rag_trace_id": a.get("trace_id"), "calls": usage["calls"]}) as g:
                g.update(output={k: row[k] for k in ("faithfulness", "answer_relevancy")},
                         usage_details={"input": usage["input_tokens"], "output": usage["output_tokens"]},
                         cost_details={"total": usage["cost_usd"]})
        for m in ("faithfulness", "answer_relevancy"):
            v = row[m].get("value")
            if a.get("trace_id") and v is not None:
                lf.create_score(trace_id=a["trace_id"], name=m, value=float(v))
    except Exception as exc:  # noqa: BLE001
        print(f"aviso langfuse: {exc}", file=sys.stderr)


def main() -> None:
    run_dir = Path(sys.argv[1])
    rows = asyncio.run(evaluate(run_dir, rpm=int(os.getenv("EVAL_RPM", "8")),
                                price_in=float(os.getenv("PRICE_EVAL_INPUT_PER_M", "0.50")),
                                price_out=float(os.getenv("PRICE_EVAL_OUTPUT_PER_M", "3.00"))))
    (run_dir / "ragas.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    (run_dir / "ragas_meta.json").write_text(json.dumps({
        "eval_model": os.getenv("EVAL_MODEL", "gemini-3-flash-preview"),
        "eval_embed_model": os.getenv("EVAL_EMBED_MODEL", "gemini-embedding-001"),
        "strictness": int(os.getenv("RAGAS_STRICTNESS", "3")),
        "versions": {p: _v(p) for p in ("ragas", "langchain-community", "openai", "instructor", "langfuse")},
        "python": sys.version.split()[0]}, indent=2), encoding="utf-8")


def _v(p: str) -> str | None:
    try:
        return metadata.version(p)
    except metadata.PackageNotFoundError:
        return None


if __name__ == "__main__":
    main()
