"""El control de regresiones pasa con resultados buenos y FALLA con resultados degradados."""
import json
import subprocess
import sys

import pytest

from conftest import ROOT
from evaluation.metrics import summarize
from evaluation.regression import check
from test_metrics import item

TH = {"min": {"recall@5": 0.6, "accuracy": 0.5, "correct_rejection_rate": 0.5, "faithfulness": 0.6},
      "ragas_min_coverage": 0.8, "max_incorrect_abstentions": 2}


def good_rows():
    rows = [item(f"a{i}", True, False, "22 [cdb-01]", ["cdb-01"]) for i in range(10)]
    rows += [item(f"u{i}", False, True) for i in range(4)]
    ragas = {r["id"]: {"faithfulness": {"value": 0.9}, "answer_relevancy": {"value": 0.8}} for r in rows}
    return rows, ragas


def test_good_results_pass():
    rows, ragas = good_rows()
    assert check(summarize(rows, ragas), TH) == []


@pytest.mark.parametrize("degrade,expected", [
    ("recall", "recall@5"), ("accuracy", "accuracy"), ("fabricate", "correct_rejection_rate"),
    ("faithfulness", "faithfulness"), ("nan", "cobertura"), ("abstain", "abstenciones"), ("no_ragas", "faithfulness"),
])
def test_degraded_results_fail(degrade, expected):
    rows, ragas = good_rows()
    if degrade == "recall":
        for r in rows[:6]:
            r["retrieved"] = [{"doc_id": "cdb-09"}] * 5
    elif degrade == "accuracy":
        for r in rows[:6]:
            r["answer"] = "No sé [cdb-01]"
    elif degrade == "fabricate":
        for r in rows[10:13]:
            r["abstained"] = False
            r["answer"] = "inventado"
    elif degrade == "faithfulness":
        ragas = {k: {"faithfulness": {"value": 0.2}, "answer_relevancy": {"value": 0.8}} for k in ragas}
    elif degrade == "nan":
        for k in list(ragas)[:5]:
            ragas[k] = {"faithfulness": {"value": float("nan")}, "answer_relevancy": {"error": "x"}}
    elif degrade == "abstain":
        for r in rows[:3]:
            r["abstained"] = True
    elif degrade == "no_ragas":
        ragas = None
    fails = check(summarize(rows, ragas), TH)
    assert any(expected in f for f in fails), fails


def test_cli_exit_code_is_nonzero_on_regression(tmp_path):
    rows, ragas = good_rows()
    for r in rows[:8]:
        r["answer"] = "mal [cdb-01]"
    run = tmp_path / "test_X"
    run.mkdir()
    (run / "answers.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (run / "ragas.jsonl").write_text("".join(json.dumps({"id": k, **v}) + "\n" for k, v in ragas.items()))
    (tmp_path / "thresholds.json").write_text(json.dumps(TH))
    p = subprocess.run([sys.executable, "-m", "evaluation.regression", str(run)], cwd=ROOT, capture_output=True, text=True,
                       env={"PYTHONPATH": f"{ROOT / 'src'}:{ROOT}", "PATH": "/usr/bin:/bin"})
    assert p.returncode == 1 and "REGRESIÓN" in p.stdout


def test_calibration_threshold_uses_only_given_scores():
    from evaluation.run import choose_threshold

    t, info = choose_threshold([0.8, 0.7, 0.75], [0.3, 0.5])
    assert 0.5 < t <= 0.7 and info["aciertos"] == 5
