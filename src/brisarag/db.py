"""Esquema y acceso a PostgreSQL + pgvector."""
from __future__ import annotations

import psycopg
from pgvector.psycopg import register_vector

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS documents (
    index_name  text        NOT NULL,
    doc_id      text        NOT NULL,
    title       text        NOT NULL,
    source_path text        NOT NULL,
    sha256      text        NOT NULL,
    ingested_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (index_name, doc_id)
);
CREATE TABLE IF NOT EXISTS chunks (
    id          bigserial PRIMARY KEY,
    index_name  text    NOT NULL,
    doc_id      text    NOT NULL,
    chunk_index int     NOT NULL,
    content     text    NOT NULL,
    sha256      text    NOT NULL,
    embedding   vector  NOT NULL,
    UNIQUE (index_name, doc_id, chunk_index),
    UNIQUE (index_name, sha256),
    FOREIGN KEY (index_name, doc_id) REFERENCES documents (index_name, doc_id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS index_meta (
    index_name  text PRIMARY KEY,
    config      jsonb NOT NULL,
    versions    jsonb NOT NULL,
    created_at  timestamptz NOT NULL DEFAULT now()
);
"""


def connect(url: str) -> psycopg.Connection:
    conn = psycopg.connect(url, autocommit=True)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    return conn


def init_schema(conn: psycopg.Connection) -> None:
    conn.execute(SCHEMA)


def reset(conn: psycopg.Connection) -> None:
    """Vacía todo: la evaluación siempre parte de un índice vacío."""
    conn.execute("DROP TABLE IF EXISTS chunks, documents, index_meta CASCADE")
    init_schema(conn)


def counts(conn: psycopg.Connection, index_name: str) -> tuple[int, int]:
    d = conn.execute("SELECT count(*) FROM documents WHERE index_name=%s", (index_name,)).fetchone()[0]
    c = conn.execute("SELECT count(*) FROM chunks WHERE index_name=%s", (index_name,)).fetchone()[0]
    return d, c
