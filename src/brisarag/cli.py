"""CLI: python -m brisarag.cli {reset,ingest,ask}"""
from __future__ import annotations

import argparse
import json
import logging

from .config import Settings, versions
from .db import connect, counts, reset
from .ingest import ingest
from .llm import OpenAICompatEmbedder, OpenAICompatGenerator
from .pipeline import answer


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("reset", help="vacía la base de datos (índice vacío)")
    sub.add_parser("ingest", help="ingiere data/raw con la configuración del entorno")
    q = sub.add_parser("ask")
    q.add_argument("question")
    args = ap.parse_args()
    cfg = Settings()
    conn = connect(cfg.database_url)
    if args.cmd == "reset":
        reset(conn)
        print("Base de datos vacía.")
    elif args.cmd == "ingest":
        rep = ingest(conn, cfg, OpenAICompatEmbedder(cfg))
        print(json.dumps({"report": rep.as_dict(), "counts": counts(conn, cfg.index_name), "versions": versions()}, indent=2))
    else:
        res = answer(args.question, conn, cfg, OpenAICompatEmbedder(cfg), OpenAICompatGenerator(cfg))
        print(json.dumps(res.as_dict(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
