"""Evaluaciones REALES (red + cuota). Excluidas por defecto: pytest -m llm"""
import asyncio
import dataclasses
import os
import sys

import pytest

from conftest import ROOT

pytestmark = pytest.mark.llm


@pytest.fixture(autouse=True)
def need_key():
    if not os.getenv("GOOGLE_API_KEY"):
        pytest.skip("GOOGLE_API_KEY no definida")


def test_real_generation_answers_with_source():
    from brisarag.config import Settings
    from brisarag.llm import OpenAICompatGenerator
    from brisarag.prompts import build_user_message, system_prompt

    cfg = dataclasses.replace(Settings(), rpm=0)
    comp = OpenAICompatGenerator(cfg).complete(
        system_prompt("v1"), build_user_message("¿Cuánto cuesta la cuota juvenil?",
                                                [("cdb-01", "Socio juvenil: 22 euros al mes.")]))
    assert "22" in comp.text and "[cdb-01]" in comp.text and comp.usage.input_tokens > 0


def test_real_embeddings_dimension():
    from brisarag.config import Settings
    from brisarag.llm import OpenAICompatEmbedder

    cfg = dataclasses.replace(Settings(), rpm=0)
    vecs, usage = OpenAICompatEmbedder(cfg).embed(["hola club"])
    assert len(vecs[0]) == cfg.embed_dim


def test_real_ragas_faithfulness_reads_value():
    sys.path.insert(0, str(ROOT / "evaluation"))
    try:
        import ragas_eval
    except ImportError:
        pytest.skip("Ragas sólo está instalado en el entorno aislado")
    meter = ragas_eval.UsageMeter()
    faith, _ = ragas_eval.build_metrics(meter)
    r = asyncio.run(ragas_eval._score(faith, user_input="¿Cuota juvenil?", response="Son 22 euros al mes.",
                                      retrieved_contexts=["Socio juvenil: 22 euros al mes."]))
    assert r.get("value") is not None and 0 <= r["value"] <= 1 and meter.calls > 0
