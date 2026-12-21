"""Métricas de recuperación, rechazo y estado de Ragas (CRITERIOS.md §2-§5)."""
import math

import pytest

from evaluation.metrics import is_correct, precision_at_k, ragas_status, recall_at_k, summarize


def R(*docs):
    return [{"doc_id": d} for d in docs]


def test_two_chunks_same_doc_count_once():
    ret = R("cdb-01", "cdb-01", "cdb-01", "cdb-02", "cdb-03")
    assert precision_at_k(ret, ["cdb-01"]) == pytest.approx(1 / 5)
    assert recall_at_k(ret, ["cdb-01"]) == 1.0


def test_denominators():
    ret = R("cdb-03", "cdb-05", "cdb-10", "cdb-03", "cdb-01")
    assert precision_at_k(ret, ["cdb-10", "cdb-03"]) == pytest.approx(2 / 5)   # k = 5
    assert recall_at_k(ret, ["cdb-10", "cdb-09"]) == pytest.approx(1 / 2)     # nº relevantes
    assert precision_at_k(R("cdb-01", "cdb-02", "cdb-03", "cdb-04", "cdb-05", "cdb-06"), ["cdb-06"]) == 0  # sólo top-5


def test_no_recall_without_relevant_docs():
    with pytest.raises(ValueError):
        recall_at_k(R("cdb-01"), [])


def item(i, answerable, abstained, answer="", sources=(), rel=("cdb-01",), must=(("22",),), ctx=("c",)):
    return {"id": i, "answerable": answerable, "abstained": abstained, "answer": answer, "sources": list(sources),
            "relevant_docs": list(rel) if answerable else [], "must_include": [list(g) for g in must] if answerable else [],
            "retrieved": R("cdb-01", "cdb-02", "cdb-03", "cdb-04", "cdb-05"), "contexts": list(ctx),
            "latency_s": 1.0, "gen_usage": {"input_tokens": 10, "output_tokens": 2},
            "embed_usage": {"input_tokens": 3}, "cost_usd": 0.001, "error": None, "invalid_citations": []}


def test_correctness_rule():
    assert is_correct(item("a", True, False, "Son 22 € [cdb-01]", ["cdb-01"]))
    assert not is_correct(item("a", True, False, "Son 22 €", []))                 # sin cita
    assert not is_correct(item("a", True, False, "Son 23 € [cdb-01]", ["cdb-01"]))  # dato mal
    assert not is_correct(item("a", True, True, "22 [cdb-01]", ["cdb-01"]))       # abstención
    assert is_correct(item("a", True, False, "Atención: PABELLÓN [cdb-01]", ["cdb-01"], must=(("pabellon",),)))


def test_summary_counts_abstentions_and_refusals_separately():
    rows = [item("a1", True, False, "22 [cdb-01]", ["cdb-01"]), item("a2", True, True),
            item("u1", False, True), item("u2", False, False, "inventado")]
    s = summarize(rows)
    assert s["generation"]["accuracy"] == 0.5 and s["generation"]["incorrect_abstention_ids"] == ["a2"]
    assert s["refusal"]["correct_rejection_rate"] == 0.5 and s["refusal"]["fabricated_answers"] == ["u2"]
    assert s["n_answerable"] == 2 and "a1" in s["retrieval"]["per_question"] and "u1" not in s["retrieval"]["per_question"]


def test_ragas_failures_are_not_evaluable_not_successes():
    rows = [item("a1", True, False, "22 [cdb-01]", ["cdb-01"]), item("a2", True, False, "x", ctx=()),
            item("a3", True, False, "x"), item("a4", True, False, "x"), item("a5", True, True)]
    ragas = {"a1": {"faithfulness": {"value": 0.8}, "answer_relevancy": {"value": 0.9}},
             "a2": {"faithfulness": {"value": 1.0}, "answer_relevancy": {"value": 1.0}},
             "a3": {"faithfulness": {"value": float("nan")}, "answer_relevancy": {"error": "timeout"}},
             "a4": {"faithfulness": {"error": "boom"}}}
    s = summarize(rows, ragas)["ragas"]["faithfulness"]
    assert s["mean"] == 0.8 and s["n_evaluated"] == 1 and s["n_eligible"] == 4
    assert s["coverage"] == 0.25 and s["abstentions_excluded"] == 1
    assert s["not_evaluable"] == {"contexto_vacio": 1, "nan": 1, "error_evaluador": 1}


def test_ragas_status_rejects_out_of_range():
    a = item("a", True, False, "x")
    assert ragas_status({"faithfulness": {"value": 1.5}}, a, "faithfulness") == (None, "nan")
    assert ragas_status(None, a, "faithfulness") == (None, "error_evaluador")
    assert math.isclose(ragas_status({"faithfulness": {"value": 0.5}}, a, "faithfulness")[0], 0.5)
