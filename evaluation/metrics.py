"""Métricas (ver CRITERIOS.md). Funciones puras, sin red: se prueban con pytest."""
from __future__ import annotations

import math
import statistics
import unicodedata

K = 5
RAGAS_METRICS = ("faithfulness", "answer_relevancy")
NOT_EVALUABLE_REASONS = ("abstencion", "contexto_vacio", "error_evaluador", "nan")


def norm(text: str) -> str:
    text = unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode()
    return text.lower()


def top_docs(retrieved: list[dict], k: int = K) -> list[str]:
    """Documentos de los k primeros fragmentos, en orden, con repetidos."""
    return [r["doc_id"] for r in retrieved[:k]]


def precision_at_k(retrieved: list[dict], relevant: list[str], k: int = K) -> float:
    """Documentos relevantes DISTINTOS en los k primeros fragmentos / k.

    Dos fragmentos del mismo documento cuentan como un único acierto.
    """
    return len(set(top_docs(retrieved, k)) & set(relevant)) / k


def recall_at_k(retrieved: list[dict], relevant: list[str], k: int = K) -> float:
    """Documentos relevantes distintos recuperados / nº de documentos relevantes."""
    if not relevant:
        raise ValueError("recall indefinido sin documentos relevantes (pregunta sin respuesta)")
    return len(set(top_docs(retrieved, k)) & set(relevant)) / len(set(relevant))


def is_correct(item: dict) -> bool:
    """Regla determinista §4: no abstención + todos los grupos must_include + cita relevante."""
    if item["abstained"]:
        return False
    text = norm(item["answer"])
    if not all(any(norm(v) in text for v in group) for group in item["must_include"]):
        return False
    return bool(set(item["sources"]) & set(item["relevant_docs"]))


def _pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    data = sorted(values)
    return round(data[min(len(data) - 1, int(q * len(data)))], 3)


def _mean(values: list[float]) -> float | None:
    return round(statistics.fmean(values), 4) if values else None


def ragas_status(result: dict | None, answer: dict, metric: str) -> tuple[float | None, str | None]:
    """(valor, motivo_no_evaluable). Nunca convierte un fallo en acierto ni en 0."""
    if answer["abstained"]:
        return None, "abstencion"
    if not answer.get("contexts"):
        return None, "contexto_vacio"
    if result is None or metric not in result:
        return None, "error_evaluador"
    r = result[metric]
    if r.get("error"):
        return None, "error_evaluador"
    v = r.get("value")
    if v is None or (isinstance(v, float) and math.isnan(v)) or not (0.0 <= float(v) <= 1.0):
        return None, "nan"
    return float(v), None


def summarize(answers: list[dict], ragas: dict[str, dict] | None = None) -> dict:
    """Resumen con denominadores explícitos. `ragas`: id → {metric: {value, error}, evaluator_usage}."""
    ans = [a for a in answers if a["answerable"]]
    una = [a for a in answers if not a["answerable"]]
    p = [precision_at_k(a["retrieved"], a["relevant_docs"]) for a in ans]
    r = [recall_at_k(a["retrieved"], a["relevant_docs"]) for a in ans]
    max_p = [min(K, len(a["relevant_docs"])) / K for a in ans]
    correct = [a["id"] for a in ans if is_correct(a)]
    wrong_abst = [a["id"] for a in ans if a["abstained"]]
    good_rej = [a["id"] for a in una if a["abstained"]]
    fabricated = [a["id"] for a in una if not a["abstained"]]
    errors = [a["id"] for a in answers if a.get("error")]
    invalid_cit = [a["id"] for a in answers if a.get("invalid_citations")]
    out = {
        "n_total": len(answers), "n_answerable": len(ans), "n_unanswerable": len(una),
        "retrieval": {
            "precision@5": _mean(p), "recall@5": _mean(r), "max_precision@5": _mean(max_p),
            "denominador": f"{len(ans)} preguntas respondibles; P@5 divide entre k=5; R@5 entre nº de docs relevantes",
            "per_question": {a["id"]: {"p@5": pp, "r@5": rr} for a, pp, rr in zip(ans, p, r)},
        },
        "generation": {
            "accuracy": round(len(correct) / len(ans), 4) if ans else None, "correct": correct,
            "incorrect": [a["id"] for a in ans if a["id"] not in correct],
            "incorrect_abstentions": len(wrong_abst), "incorrect_abstention_ids": wrong_abst,
            "invalid_citation_ids": invalid_cit,
        },
        "refusal": {
            "correct_rejection_rate": round(len(good_rej) / len(una), 4) if una else None,
            "correct_rejections": good_rej, "fabricated_answers": fabricated,
            "denominador": f"{len(una)} preguntas sin respuesta",
        },
        "errors": errors,
        "latency_s": {"p50": _pct([a["latency_s"] for a in answers], 0.5),
                      "p95": _pct([a["latency_s"] for a in answers], 0.95)},
        "tokens_rag": {"gen_input": sum(a["gen_usage"]["input_tokens"] for a in answers),
                       "gen_output": sum(a["gen_usage"]["output_tokens"] for a in answers),
                       "embed_input": sum(a["embed_usage"]["input_tokens"] for a in answers)},
        "cost_rag_usd": round(sum(a["cost_usd"] for a in answers), 6),
    }
    if ragas is not None:
        rg: dict = {}
        eligible = [a for a in answers if not a["abstained"]]
        for m in RAGAS_METRICS:
            vals, reasons = [], {k: 0 for k in NOT_EVALUABLE_REASONS}
            for a in eligible:
                v, why = ragas_status(ragas.get(a["id"]), a, m)
                if why:
                    reasons[why] += 1
                else:
                    vals.append(v)
            rg[m] = {"mean": _mean(vals), "n_evaluated": len(vals), "n_eligible": len(eligible),
                     "coverage": round(len(vals) / len(eligible), 4) if eligible else None,
                     "not_evaluable": {k: v for k, v in reasons.items() if v},
                     "abstentions_excluded": len(answers) - len(eligible)}
        ev_tokens = {"input": 0, "output": 0}
        ev_cost = 0.0
        for v in ragas.values():
            u = v.get("evaluator_usage") or {}
            ev_tokens["input"] += u.get("input_tokens", 0)
            ev_tokens["output"] += u.get("output_tokens", 0)
            ev_cost += u.get("cost_usd", 0.0)
        rg["evaluator_tokens"] = ev_tokens
        rg["evaluator_cost_usd"] = round(ev_cost, 6)
        out["ragas"] = rg
    return out
