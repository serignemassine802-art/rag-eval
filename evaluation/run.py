"""Orquestación de la evaluación (entorno de la aplicación).

    python -m evaluation.run rebuild            # índice vacío → ingesta de A y B
    python -m evaluation.run calibrate          # SOLO validación: umbral + prompt → selection.json
    python -m evaluation.run thresholds         # umbrales de regresión desde validación (tras Ragas)
    python -m evaluation.run test --config A    # conjunto de test con la selección congelada
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

from brisarag import tracing
from brisarag.config import ROOT, Settings, versions
from brisarag.db import connect, counts, reset
from brisarag.ingest import ingest
from brisarag.llm import OpenAICompatEmbedder, OpenAICompatGenerator, RateLimiter
from brisarag.pipeline import answer
from brisarag.retrieve import search

from .metrics import summarize

log = logging.getLogger("evaluation")
RESULTS = ROOT / "results"
DATA = ROOT / "data" / "eval"
# La ÚNICA variable que cambia entre configuraciones
CONFIGS = {"A": {"chunk_size": 300}, "B": {"chunk_size": 1200}}


def load_set(name: str) -> list[dict]:
    return [json.loads(line) for line in (DATA / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]


def cfg_for(config: str, **extra) -> Settings:
    return dataclasses.replace(Settings(), **CONFIGS[config], **extra)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def rebuild() -> dict:
    base = Settings()
    conn = connect(base.database_url)
    reset(conn)
    assert all(c == (0, 0) for c in (counts(conn, cfg_for(k).index_name) for k in CONFIGS)), "el índice no está vacío"
    limiter = RateLimiter(base.rpm)
    out = {"started": now(), "versions": versions(), "configs": {}}
    for name in CONFIGS:
        cfg = cfg_for(name)
        rep = ingest(conn, cfg, OpenAICompatEmbedder(cfg, limiter=limiter))
        out["configs"][name] = {"settings": cfg.as_dict(), "ingest": rep.as_dict(), "counts": counts(conn, cfg.index_name)}
    out["finished"] = now()
    write_json(RESULTS / "rebuild.json", out)
    return out


def run_set(items: list[dict], cfg: Settings, run_name: str) -> list[dict]:
    conn = connect(cfg.database_url)
    limiter = RateLimiter(cfg.rpm)
    emb, gen = OpenAICompatEmbedder(cfg, limiter=limiter), OpenAICompatGenerator(cfg, limiter=limiter)
    rows = []
    for it in items:
        res = answer(it["question"], conn, cfg, emb, gen, session_id=run_name, tags=[run_name, cfg.index_name])
        row = {**it, **res.as_dict()}
        rows.append(row)
        log.info("%s %s abst=%s sources=%s", run_name, it["id"], res.abstained, res.sources)
    tracing.flush()
    d = RESULTS / run_name
    d.mkdir(parents=True, exist_ok=True)
    (d / "answers.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    write_json(d / "run_meta.json", {"run": run_name, "finished": now(), "settings": cfg.as_dict(), "versions": versions()})
    return rows


def choose_threshold(best_answerable: list[float], best_unanswerable: list[float]) -> tuple[float, dict]:
    """Umbral que más preguntas clasifica bien (respondible ≥ t > sin respuesta).

    Empate → el más bajo (prefiere responder a rechazar). Sólo usa validación.
    """
    scores = sorted(set(best_answerable + best_unanswerable))
    candidates = [0.0] + [(a + b) / 2 for a, b in zip(scores, scores[1:])] + [scores[-1] + 1e-6 if scores else 1.0]
    best_t, best_ok = 0.0, -1
    for t in candidates:
        ok = sum(s >= t for s in best_answerable) + sum(s < t for s in best_unanswerable)
        if ok > best_ok:
            best_t, best_ok = t, ok
    return round(best_t, 4), {"aciertos": best_ok, "total": len(best_answerable) + len(best_unanswerable)}


def calibrate() -> dict:
    items = load_set("validation")
    cfg = cfg_for("A")
    conn = connect(cfg.database_url)
    emb = OpenAICompatEmbedder(cfg)
    best = {}
    for it in items:
        hits, _ = search(conn, cfg.index_name, emb, it["question"], cfg.top_k)
        best[it["id"]] = max((h.score for h in hits), default=0.0)
    t, info = choose_threshold([best[i["id"]] for i in items if i["answerable"]],
                               [best[i["id"]] for i in items if not i["answerable"]])
    prompt_scores = {}
    for pv in ("v1", "v2"):
        rows = run_set(items, cfg_for("A", min_similarity=t, prompt_version=pv), f"validation_{pv}")
        s = summarize(rows)
        prompt_scores[pv] = {"accuracy": s["generation"]["accuracy"],
                             "correct_rejection_rate": s["refusal"]["correct_rejection_rate"],
                             "incorrect_abstentions": s["generation"]["incorrect_abstentions"],
                             "score": (s["generation"]["accuracy"] or 0) + (s["refusal"]["correct_rejection_rate"] or 0)
                             - 0.1 * s["generation"]["incorrect_abstentions"]}
    chosen = max(prompt_scores, key=lambda k: (prompt_scores[k]["score"], k == "v1"))
    sel = {"created": now(), "based_on": "validation", "config_used": "A", "min_similarity": t,
           "threshold_search": info, "best_scores_validation": best, "prompt_version": chosen,
           "prompt_scores": prompt_scores, "frozen": True}
    write_json(RESULTS / "selection.json", sel)
    # La ejecución de validación con la selección es la base de los umbrales de regresión
    (RESULTS / "validation").mkdir(parents=True, exist_ok=True)
    src = RESULTS / f"validation_{chosen}" / "answers.jsonl"
    (RESULTS / "validation" / "answers.jsonl").write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    return sel


def selection() -> dict:
    path = RESULTS / "selection.json"
    if not path.exists():
        raise SystemExit("Falta results/selection.json: ejecuta primero `calibrate` (validación).")
    return json.loads(path.read_text(encoding="utf-8"))


def load_answers(run: str) -> list[dict]:
    return [json.loads(l) for l in (RESULTS / run / "answers.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]


def load_ragas(run: str) -> dict | None:
    p = RESULTS / run / "ragas.jsonl"
    if not p.exists():
        return None
    return {r["id"]: r for r in map(json.loads, p.read_text(encoding="utf-8").splitlines()) if r}


MARGINS = {"recall@5": 0.15, "accuracy": 0.20, "correct_rejection_rate": 0.34, "faithfulness": 0.15}
FLOORS = {"recall@5": 0.60, "accuracy": 0.50, "correct_rejection_rate": 0.50, "faithfulness": 0.60}


def thresholds() -> dict:
    s = summarize(load_answers("validation"), load_ragas("validation"))
    val = {"recall@5": s["retrieval"]["recall@5"], "accuracy": s["generation"]["accuracy"],
           "correct_rejection_rate": s["refusal"]["correct_rejection_rate"],
           "faithfulness": (s.get("ragas") or {}).get("faithfulness", {}).get("mean")}
    th = {k: (max(FLOORS[k], round(v - MARGINS[k], 4)) if v is not None else FLOORS[k]) for k, v in val.items()}
    out = {"created": now(), "source": "validation", "validation_values": val, "margins": MARGINS, "floors": FLOORS,
           "min": th, "ragas_min_coverage": 0.80, "max_incorrect_abstentions": 2}
    write_json(RESULTS / "thresholds.json", out)
    return out


def test(config: str) -> None:
    sel = selection()
    if not (RESULTS / "thresholds.json").exists():
        raise SystemExit("Falta results/thresholds.json: los umbrales se fijan con validación ANTES del test.")
    cfg = cfg_for(config, min_similarity=sel["min_similarity"], prompt_version=sel["prompt_version"])
    run_set(load_set("test"), cfg, f"test_{config}")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["rebuild", "calibrate", "thresholds", "test"])
    ap.add_argument("--config", choices=sorted(CONFIGS), default="A")
    a = ap.parse_args()
    t0 = time.time()
    if a.cmd == "rebuild":
        print(json.dumps(rebuild(), indent=2, ensure_ascii=False))
    elif a.cmd == "calibrate":
        print(json.dumps(calibrate(), indent=2, ensure_ascii=False))
    elif a.cmd == "thresholds":
        print(json.dumps(thresholds(), indent=2, ensure_ascii=False))
    else:
        test(a.config)
    log.info("%s terminado en %.1f s", a.cmd, time.time() - t0)


if __name__ == "__main__":
    main()
