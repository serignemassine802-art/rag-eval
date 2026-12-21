"""Control de regresiones: compara un resumen con los umbrales fijados en validación.

    python -m evaluation.regression results/test_A     # código de salida 1 si hay regresión
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from .metrics import summarize


def check(summary: dict, th: dict) -> list[str]:
    """Lista de fallos (vacía = pasa). Un valor ausente (None) cuenta como fallo, no como aprobado."""
    fails = []
    mins = th["min"]
    actual = {
        "recall@5": summary["retrieval"]["recall@5"],
        "accuracy": summary["generation"]["accuracy"],
        "correct_rejection_rate": summary["refusal"]["correct_rejection_rate"],
        "faithfulness": (summary.get("ragas") or {}).get("faithfulness", {}).get("mean"),
    }
    for k, minimum in mins.items():
        v = actual.get(k)
        if v is None:
            fails.append(f"{k}: sin valor (no evaluable) — mínimo {minimum}")
        elif v < minimum:
            fails.append(f"{k}: {v} < mínimo {minimum}")
    cov = (summary.get("ragas") or {}).get("faithfulness", {}).get("coverage")
    if cov is None or cov < th["ragas_min_coverage"]:
        fails.append(f"cobertura Ragas: {cov} < {th['ragas_min_coverage']}")
    ia = summary["generation"]["incorrect_abstentions"]
    if ia > th["max_incorrect_abstentions"]:
        fails.append(f"abstenciones incorrectas: {ia} > {th['max_incorrect_abstentions']}")
    return fails


def main() -> None:
    run = Path(sys.argv[1])
    root = run.parent
    th = json.loads((root / "thresholds.json").read_text(encoding="utf-8"))
    answers = [json.loads(l) for l in (run / "answers.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    rp = run / "ragas.jsonl"
    ragas = {r["id"]: r for r in map(json.loads, rp.read_text(encoding="utf-8").splitlines())} if rp.exists() else None
    fails = check(summarize(answers, ragas), th)
    if fails:
        print(f"REGRESIÓN en {run.name}:\n  - " + "\n  - ".join(fails))
        sys.exit(1)
    print(f"OK {run.name}: todas las métricas superan los umbrales de validación")


if __name__ == "__main__":
    main()
