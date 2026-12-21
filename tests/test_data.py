"""Integridad de los datos de evaluación (CRITERIOS.md §1)."""
from conftest import DATA, load

from brisarag.ingest import load_raw
from evaluation.metrics import norm


def test_test_set_sizes():
    t = load("test")
    assert len(t) == 20
    assert sum(i["answerable"] for i in t) == 14
    assert sum(not i["answerable"] for i in t) == 6


def test_answerable_items_have_reference_and_docs():
    docs = {d.doc_id for d in load_raw(DATA / "raw")}
    for i in load("test") + load("validation"):
        if i["answerable"]:
            assert i["reference_answer"] and i["must_include"] and i["relevant_docs"]
            assert set(i["relevant_docs"]) <= docs
        else:
            assert i["relevant_docs"] == [] and i["must_include"] == []


def test_validation_is_disjoint_from_test():
    t, v = load("test"), load("validation")
    assert not {i["id"] for i in t} & {i["id"] for i in v}
    assert not {norm(i["question"]) for i in t} & {norm(i["question"]) for i in v}


def test_at_least_eight_raw_documents():
    assert len(load_raw(DATA / "raw")) >= 8


def test_unanswerable_topics_absent_from_documents():
    corpus = norm(" ".join(d.text for d in load_raw(DATA / "raw")))
    for kw in ("parking", "presidente", "sauna", "65 anos", "bizum", "titulos de liga", "yoga", "telefono", "universitari"):
        assert kw not in corpus, kw
