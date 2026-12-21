#!/usr/bin/env bash
# Orden: tests sin red → tests reales (@llm) → reconstrucción completa y evaluación → regresiones.
set -uo pipefail
cd /app
echo "== pytest (sin llm)"; pytest || exit 1
echo "== pytest -m llm (llamadas reales)"; pytest -m llm || echo "AVISO: tests llm fallidos (ver arriba)"
SKIP_REGRESSION=1 bash scripts/run_all.sh 2>&1 | tee /tmp/run_log.txt
status=${PIPESTATUS[0]}
cp /tmp/run_log.txt results/run_log.txt
[ "$status" -ne 0 ] && { echo "La evaluación falló (código $status)"; exit "$status"; }
python -m evaluation.regression results/test_A | tee results/regression_A.txt
exit 0
