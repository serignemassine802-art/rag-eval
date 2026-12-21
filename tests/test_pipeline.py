"""Generación con fuentes, rechazo y errores con respuestas simuladas (sin red)."""
import dataclasses

import pytest

from brisarag.ingest import ingest
from brisarag.llm import LLMError, with_retries
from brisarag.pipeline import answer, parse_response
from brisarag.prompts import ABSTAIN_MARK, ABSTAIN_TEXT, PROMPTS, build_user_message, system_prompt
from conftest import ScriptedGenerator


def test_parse_response_valid_and_invalid_citations():
    abst, ok, bad = parse_response("Cuesta 22 euros [cdb-01]. Ver también [cdb-09].", ["cdb-01", "cdb-02"])
    assert not abst and ok == ["cdb-01"] and bad == ["cdb-09"]


def test_parse_response_grouped_citations():
    # Caso real (t14): el modelo agrupó dos fuentes en un solo corchete.
    abst, ok, bad = parse_response("Prioridad en la inscripción [cdb-09, cdb-07]. Precio [cdb-09].", ["cdb-09", "cdb-07"])
    assert not abst and ok == ["cdb-09", "cdb-07"] and bad == []


def test_parse_response_abstention_and_empty():
    assert parse_response(ABSTAIN_MARK, ["cdb-01"])[0]
    assert parse_response("   ", ["cdb-01"])[0]


def test_prompts_require_citations_and_abstention():
    for v in PROMPTS:
        assert ABSTAIN_MARK in system_prompt(v) and "[cdb-" in system_prompt(v)
    with pytest.raises(ValueError):
        system_prompt("v99")
    msg = build_user_message("¿Q?", [("cdb-01", "texto")])
    assert "[cdb-01]\ntexto" in msg and msg.endswith("Pregunta: ¿Q?")


def test_retries_transient_errors_then_succeeds():
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise RuntimeError("503 UNAVAILABLE high demand")
        return "ok"

    assert with_retries(flaky, 5, sleep=lambda s: None) == "ok" and len(calls) == 3


def test_non_retryable_error_fails_fast():
    calls = []

    def bad():
        calls.append(1)
        raise RuntimeError("400 invalid argument")

    with pytest.raises(LLMError):
        with_retries(bad, 5, sleep=lambda s: None)
    assert len(calls) == 1


@pytest.mark.db
def test_answer_with_sources(conn, cfg, embedder):
    ingest(conn, cfg, embedder)
    gen = ScriptedGenerator("La cuota juvenil es de 22 euros al mes [cdb-01].")
    r = answer("¿Cuánto cuesta la cuota de socio juvenil?", conn, cfg, embedder, gen)
    assert not r.abstained and r.sources == ["cdb-01"] and r.invalid_citations == []
    assert len(r.retrieved) == cfg.top_k and r.contexts and r.gen_usage["input_tokens"] == 100
    assert r.cost_usd > 0 and r.latency_s >= 0
    assert "[cdb-01]" in gen.calls[0][1]  # los fragmentos llegan con su id


@pytest.mark.db
def test_below_threshold_abstains_without_calling_llm(conn, cfg, embedder):
    ingest(conn, cfg, embedder)
    gen = ScriptedGenerator()  # si se llamara, fallaría (lista vacía)
    r = answer("¿Hay parking?", conn, dataclasses.replace(cfg, min_similarity=0.999), embedder, gen)
    assert r.abstained and r.abstain_reason == "umbral" and r.answer == ABSTAIN_TEXT and gen.calls == []


@pytest.mark.db
def test_model_abstention_mark(conn, cfg, embedder):
    ingest(conn, cfg, embedder)
    r = answer("¿Quién es el presidente?", conn, cfg, embedder, ScriptedGenerator(ABSTAIN_MARK))
    assert r.abstained and r.abstain_reason == "modelo" and r.sources == []


@pytest.mark.db
def test_generation_error_is_recorded_not_hidden(conn, cfg, embedder):
    ingest(conn, cfg, embedder)
    r = answer("¿Horario del sábado?", conn, cfg, embedder, ScriptedGenerator(LLMError("503 tras reintentos")))
    assert r.abstained and r.abstain_reason == "error" and "503" in r.error


@pytest.mark.db
def test_invented_citation_is_flagged(conn, cfg, embedder):
    ingest(conn, cfg, embedder)
    r = answer("¿Horario del sábado?", conn, cfg, embedder, ScriptedGenerator("Cierra a las 20:00 [cdb-99]."))
    assert r.sources == [] and r.invalid_citations == ["cdb-99"]


@pytest.mark.db
def test_empty_question_is_an_error(conn, cfg, embedder):
    ingest(conn, cfg, embedder)
    r = answer("   ", conn, cfg, embedder, ScriptedGenerator())
    assert r.abstained and r.error and r.error.startswith("retrieval")


def test_usage_counts_reasoning_tokens_as_output():
    from types import SimpleNamespace

    from brisarag.llm import usage_from

    u = usage_from(SimpleNamespace(prompt_tokens=10, completion_tokens=6, total_tokens=251))
    assert (u.input_tokens, u.output_tokens) == (10, 241)
    assert usage_from(SimpleNamespace(prompt_tokens=10, completion_tokens=6, total_tokens=0)).output_tokens == 6
    assert usage_from(None).input_tokens == 0
