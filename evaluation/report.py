"""Informe comparativo A vs B (mismo test, mismo evaluador) → results/report.md + summary.json"""
from __future__ import annotations

import json
from pathlib import Path

from brisarag.config import ROOT

from .metrics import summarize
from .regression import check

RESULTS = ROOT / "results"


def _load(run: str):
    d = RESULTS / run
    answers = [json.loads(l) for l in (d / "answers.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    rp = d / "ragas.jsonl"
    ragas = {r["id"]: r for r in map(json.loads, rp.read_text(encoding="utf-8").splitlines())} if rp.exists() else None
    meta = json.loads((d / "run_meta.json").read_text(encoding="utf-8"))
    rmeta = json.loads((d / "ragas_meta.json").read_text(encoding="utf-8")) if (d / "ragas_meta.json").exists() else {}
    return answers, ragas, meta, rmeta


def fmt(v, pct=False):
    if v is None:
        return "—"
    if pct:
        return f"{v * 100:.0f} %"
    if isinstance(v, int):
        return str(v)
    if v != 0 and abs(v) < 0.01:
        return f"{v:.6f}"
    return f"{v:.2f}"


def arrow(a, b, higher_better=True):
    if a is None or b is None or a == b:
        return "="
    return "▲ mejor" if (b > a) == higher_better else "▼ peor"


def build() -> str:
    th = json.loads((RESULTS / "thresholds.json").read_text(encoding="utf-8"))
    sel = json.loads((RESULTS / "selection.json").read_text(encoding="utf-8"))
    runs = {}
    for name in ("test_A", "test_B"):
        a, r, m, rm = _load(name)
        runs[name] = {"summary": summarize(a, r), "meta": m, "ragas_meta": rm, "answers": a,
                      "fails": None}
        runs[name]["fails"] = check(runs[name]["summary"], th)
    (RESULTS / "summary.json").write_text(json.dumps({k: v["summary"] for k, v in runs.items()}, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
    A, B = runs["test_A"]["summary"], runs["test_B"]["summary"]
    ma, mb = runs["test_A"]["meta"]["settings"], runs["test_B"]["meta"]["settings"]

    def rg(s, m, key):
        x = (s.get("ragas") or {}).get(m) or {}
        return x.get(key)

    rows = [
        ("precision@5 (docs distintos / 5)", A["retrieval"]["precision@5"], B["retrieval"]["precision@5"], True),
        ("recall@5 (docs distintos / docs relevantes)", A["retrieval"]["recall@5"], B["retrieval"]["recall@5"], True),
        ("Exactitud (criterio §4, /14)", A["generation"]["accuracy"], B["generation"]["accuracy"], True),
        ("Rechazo correcto (/6 sin respuesta)", A["refusal"]["correct_rejection_rate"], B["refusal"]["correct_rejection_rate"], True),
        ("Abstenciones incorrectas (nº, /14)", A["generation"]["incorrect_abstentions"], B["generation"]["incorrect_abstentions"], False),
        ("Faithfulness media (sobre evaluadas)", rg(A, "faithfulness", "mean"), rg(B, "faithfulness", "mean"), True),
        ("  cobertura Faithfulness", rg(A, "faithfulness", "coverage"), rg(B, "faithfulness", "coverage"), True),
        ("Response Relevancy media", rg(A, "answer_relevancy", "mean"), rg(B, "answer_relevancy", "mean"), True),
        ("  cobertura Response Relevancy", rg(A, "answer_relevancy", "coverage"), rg(B, "answer_relevancy", "coverage"), True),
        ("Latencia p50 (s)", A["latency_s"]["p50"], B["latency_s"]["p50"], False),
        ("Latencia p95 (s)", A["latency_s"]["p95"], B["latency_s"]["p95"], False),
        ("Coste RAG total (USD, tarifa de pago)", A["cost_rag_usd"], B["cost_rag_usd"], False),
        ("Coste evaluador total (USD, aparte)", (A.get("ragas") or {}).get("evaluator_cost_usd"),
         (B.get("ragas") or {}).get("evaluator_cost_usd"), False),
    ]
    L = ["# Informe de evaluación — RAG Club Deportivo Brisamar", "",
         f"Única variable cambiada: **CHUNK_SIZE** A = {ma['chunk_size']} vs B = {mb['chunk_size']} caracteres "
         f"(solape {ma['chunk_overlap']}, prompt `{ma['prompt_version']}`, MIN_SIMILARITY = {ma['min_similarity']}, "
         f"top-k = {ma['top_k']}).", "",
         f"Modelos: generación `{ma['gen_model']}`, embeddings `{ma['embed_model']}` ({ma['embed_dim']} dim), "
         f"evaluador `{runs['test_A']['ragas_meta'].get('eval_model', '—')}` + `{runs['test_A']['ragas_meta'].get('eval_embed_model', '—')}`. "
         f"Ragas {runs['test_A']['ragas_meta'].get('versions', {}).get('ragas', '—')}, "
         f"langchain-community {runs['test_A']['ragas_meta'].get('versions', {}).get('langchain-community', '—')}. "
         f"Commit `{runs['test_A']['meta']['versions'].get('git_sha')}`.", "",
         f"Selección congelada en validación ({sel['created']}): prompt `{sel['prompt_version']}`, umbral {sel['min_similarity']}. "
         f"Umbrales de regresión fijados en validación ({th['created']}).", "",
         "## Tabla comparativa (conjunto de test: 14 respondibles + 6 sin respuesta)", "",
         "| Métrica | A | B | B vs A |", "|---|---|---|---|"]
    for name, a, b, hb in rows:
        L.append(f"| {name} | {fmt(a)} | {fmt(b)} | {arrow(a, b, hb)} |")
    L += ["", f"Máximo alcanzable de precision@5 (por documentos relevantes / 5): {fmt(A['retrieval']['max_precision@5'])}.", ""]
    for name in ("test_A", "test_B"):
        s = runs[name]["summary"]
        L += [f"## Fallos y cobertura — {name}", "",
              f"- Respuestas incorrectas (§4): {', '.join(s['generation']['incorrect']) or 'ninguna'}",
              f"- Abstenciones incorrectas: {', '.join(s['generation']['incorrect_abstention_ids']) or 'ninguna'}",
              f"- Respuestas inventadas a preguntas sin respuesta: {', '.join(s['refusal']['fabricated_answers']) or 'ninguna'}",
              f"- Citas inválidas: {', '.join(s['generation']['invalid_citation_ids']) or 'ninguna'}",
              f"- Errores del sistema: {', '.join(s['errors']) or 'ninguno'}"]
        for m in ("faithfulness", "answer_relevancy"):
            x = (s.get("ragas") or {}).get(m)
            if x:
                L.append(f"- {m}: evaluadas {x['n_evaluated']}/{x['n_eligible']} elegibles "
                         f"(cobertura {fmt(x['coverage'], True)}); no evaluables: {x['not_evaluable'] or 'ninguna'}; "
                         f"abstenciones excluidas: {x['abstentions_excluded']}")
        ev = (s.get("ragas") or {}).get("evaluator_tokens")
        L.append(f"- Tokens RAG: {s['tokens_rag']} · tokens evaluador (separados): {ev}")
        f = runs[name]["fails"]
        L.append(f"- **Control de regresiones**: {'PASA' if not f else 'FALLA → ' + '; '.join(f)}")
        L.append("")
    L += ["## Detalle por pregunta (A)", "", "| id | resp. | abst. | fuentes | P@5 | R@5 | correcta |", "|---|---|---|---|---|---|---|"]
    pq = A["retrieval"]["per_question"]
    for a in runs["test_A"]["answers"]:
        q = pq.get(a["id"], {})
        L.append(f"| {a['id']} | {'sí' if a['answerable'] else 'no'} | {'sí' if a['abstained'] else 'no'} | "
                 f"{', '.join(a['sources']) or '—'} | {fmt(q.get('p@5'))} | {fmt(q.get('r@5'))} | "
                 f"{'sí' if a['id'] in A['generation']['correct'] else ('—' if not a['answerable'] else 'no')} |")
    report = "\n".join(L) + "\n"
    (RESULTS / "report.md").write_text(report, encoding="utf-8")
    return report


if __name__ == "__main__":
    print(build())
