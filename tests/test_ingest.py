"""Ingesta: fragmentación, idempotencia, sin duplicados, errores de formato."""
import shutil

import pytest

from brisarag.db import counts
from brisarag.ingest import IngestError, chunk_text, ingest, load_raw, parse_doc
from conftest import DATA, load


def test_chunks_respect_size_and_cover_text():
    text = load_raw(DATA / "raw")[0].text
    for size in (120, 300, 1200):
        chunks = chunk_text(text, size, 30)
        assert all(len(c) <= size for c in chunks)
        joined = " ".join(chunks)
        for word in ("38", "22", "85", "B-7", "septiembre"):
            assert word in joined


def test_chunk_params_validated():
    with pytest.raises(ValueError):
        chunk_text("abc", 100, 100)


@pytest.mark.parametrize("content,msg", [("sin cabecera", "cabecera"), ("---\nid: x\n---\ntexto", "title"),
                                         ("---\nid: x\ntitle: t\n---\n   ", "vacío")])
def test_malformed_documents_rejected(tmp_path, content, msg):
    p = tmp_path / "d.md"
    p.write_text(content, encoding="utf-8")
    with pytest.raises(IngestError, match=msg):
        parse_doc(p)


def test_duplicate_doc_ids_rejected(tmp_path):
    for p in DATA.joinpath("raw").glob("*.md"):
        shutil.copy(p, tmp_path / p.name)
    shutil.copy(DATA / "raw" / "cdb-01-cuotas.md", tmp_path / "copia.md")
    with pytest.raises(IngestError, match="repetidos"):
        load_raw(tmp_path)


@pytest.mark.db
def test_ingest_is_idempotent_without_duplicates(conn, cfg, embedder):
    r1 = ingest(conn, cfg, embedder)
    n1 = counts(conn, cfg.index_name)
    assert r1.docs_new == 10 and n1[0] == 10 and n1[1] == r1.chunks_inserted > 10
    r2 = ingest(conn, cfg, embedder)
    assert r2.docs_new == 0 and r2.docs_unchanged == 10 and r2.chunks_inserted == 0
    assert counts(conn, cfg.index_name) == n1
    dup = conn.execute("SELECT count(*) - count(DISTINCT (doc_id, content)) FROM chunks").fetchone()[0]
    assert dup == 0


@pytest.mark.db
def test_changed_document_replaces_its_chunks(conn, cfg, embedder, tmp_path):
    for p in DATA.joinpath("raw").glob("*.md"):
        shutil.copy(p, tmp_path / p.name)
    ingest(conn, cfg, embedder, raw_dir=tmp_path)
    p = tmp_path / "cdb-10-tienda.md"
    p.write_text(p.read_text(encoding="utf-8").replace("15 días", "20 días"), encoding="utf-8")
    r = ingest(conn, cfg, embedder, raw_dir=tmp_path)
    assert r.docs_new == 1 and r.docs_unchanged == 9
    texts = [t for (t,) in conn.execute("SELECT content FROM chunks WHERE doc_id='cdb-10'").fetchall()]
    assert any("20 días" in t for t in texts) and not any("15 días" in t for t in texts)


@pytest.mark.db
def test_eval_questions_and_answers_are_not_indexed(conn, cfg, embedder):
    ingest(conn, cfg, embedder)
    raw_files = {p.name for p in (DATA / "raw").glob("*.md")}
    indexed = {f for (f,) in conn.execute("SELECT source_path FROM documents").fetchall()}
    assert indexed == raw_files  # sólo documentos en bruto; nada de data/eval
    corpus = " ".join(t for (t,) in conn.execute("SELECT content FROM chunks").fetchall())
    for item in load("test") + load("validation"):
        assert item["question"] not in corpus


@pytest.mark.db
def test_configs_use_separate_indexes(conn, cfg, embedder):
    import dataclasses

    other = dataclasses.replace(cfg, chunk_size=1200)
    ingest(conn, cfg, embedder)
    ingest(conn, other, embedder)
    assert cfg.index_name != other.index_name
    assert counts(conn, other.index_name)[1] < counts(conn, cfg.index_name)[1]
