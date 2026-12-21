"""Ingesta: documentos en bruto → fragmentos → embeddings → pgvector (idempotente, sin duplicados)."""
from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import Settings, versions
from .db import init_schema
from .llm import Embedder, Usage

log = logging.getLogger("brisarag.ingest")
_FRONT = re.compile(r"\A---\n(.*?)\n---\n", re.S)


@dataclass
class RawDoc:
    doc_id: str
    title: str
    text: str
    path: str

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()


class IngestError(ValueError):
    pass


def parse_doc(path: Path) -> RawDoc:
    raw = path.read_text(encoding="utf-8")
    m = _FRONT.match(raw)
    if not m:
        raise IngestError(f"{path.name}: falta la cabecera con id y title")
    meta = dict(line.split(":", 1) for line in m.group(1).splitlines() if ":" in line)
    meta = {k.strip(): v.strip() for k, v in meta.items()}
    if not meta.get("id") or not meta.get("title"):
        raise IngestError(f"{path.name}: la cabecera necesita id y title")
    body = raw[m.end():].strip()
    if not body:
        raise IngestError(f"{path.name}: documento vacío")
    return RawDoc(meta["id"], meta["title"], body, path.name)


def load_raw(raw_dir: Path) -> list[RawDoc]:
    docs = [parse_doc(p) for p in sorted(raw_dir.glob("*.md"))]
    if not docs:
        raise IngestError(f"No hay documentos .md en {raw_dir}")
    ids = [d.doc_id for d in docs]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        raise IngestError(f"ids de documento repetidos: {sorted(dup)}")
    return docs


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """Fragmenta por párrafos/líneas; agrupa hasta `size` caracteres con `overlap` de solape.

    Las piezas más largas que `size` se cortan por frases y, si hace falta, por caracteres.
    """
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("Se requiere 0 <= overlap < size")
    pieces: list[str] = []
    for block in re.split(r"\n\s*\n", text):
        block = block.strip()
        if not block:
            continue
        if len(block) <= size:
            pieces.append(block)
            continue
        for sent in re.split(r"(?<=[.!?])\s+|\n", block):
            sent = sent.strip()
            while len(sent) > size:
                pieces.append(sent[:size])
                sent = sent[size - overlap:]
            if sent:
                pieces.append(sent)
    chunks: list[str] = []
    current = ""
    for p in pieces:
        if current and len(current) + 1 + len(p) > size:
            chunks.append(current)
            tail = current[-overlap:] if overlap else ""
            current = (tail + " " + p).strip() if tail and len(tail) + 1 + len(p) <= size else p
        else:
            current = (current + "\n" + p).strip() if current else p
    if current:
        chunks.append(current)
    return chunks


@dataclass
class IngestReport:
    index_name: str
    docs_seen: int
    docs_new: int
    docs_unchanged: int
    chunks_inserted: int
    chunks_skipped_duplicate: int
    embed_usage: Usage

    def as_dict(self) -> dict:
        d = self.__dict__.copy()
        d["embed_usage"] = self.embed_usage.__dict__
        return d


def ingest(conn, cfg: Settings, embedder: Embedder, raw_dir: Path | None = None) -> IngestReport:
    init_schema(conn)
    docs = load_raw(raw_dir or cfg.raw_dir)
    index = cfg.index_name
    usage = Usage()
    new = unchanged = inserted = skipped = 0
    for doc in docs:
        row = conn.execute("SELECT sha256 FROM documents WHERE index_name=%s AND doc_id=%s", (index, doc.doc_id)).fetchone()
        if row and row[0] == doc.sha256:
            unchanged += 1
            continue
        chunks = chunk_text(doc.text, cfg.chunk_size, cfg.chunk_overlap)
        prefixed = [f"{doc.title}\n{c}" for c in chunks]  # el título da contexto al fragmento
        vectors, u = embedder.embed(prefixed, kind="document")
        usage.add(u)
        with conn.transaction():
            conn.execute("DELETE FROM documents WHERE index_name=%s AND doc_id=%s", (index, doc.doc_id))
            conn.execute("INSERT INTO documents (index_name, doc_id, title, source_path, sha256) VALUES (%s,%s,%s,%s,%s)",
                         (index, doc.doc_id, doc.title, doc.path, doc.sha256))
            for i, (content, vec) in enumerate(zip(prefixed, vectors)):
                h = hashlib.sha256(content.encode("utf-8")).hexdigest()
                cur = conn.execute(
                    "INSERT INTO chunks (index_name, doc_id, chunk_index, content, sha256, embedding) "
                    "VALUES (%s,%s,%s,%s,%s,%s) ON CONFLICT (index_name, sha256) DO NOTHING",
                    (index, doc.doc_id, i, content, h, np.array(vec, dtype=np.float32)))
                if cur.rowcount:
                    inserted += 1
                else:
                    skipped += 1
        new += 1
    conn.execute(
        "INSERT INTO index_meta (index_name, config, versions) VALUES (%s,%s,%s) "
        "ON CONFLICT (index_name) DO UPDATE SET config=excluded.config, versions=excluded.versions, created_at=now()",
        (index, json.dumps(cfg.as_dict()), json.dumps(versions())))
    rep = IngestReport(index, len(docs), new, unchanged, inserted, skipped, usage)
    log.info("ingest %s", rep.as_dict())
    return rep
