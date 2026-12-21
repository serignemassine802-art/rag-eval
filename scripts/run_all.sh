#!/usr/bin/env bash
# Reconstrucción completa y evaluación, en orden. Parte SIEMPRE de un índice vacío.
#   APP_PY  = intérprete del entorno de la aplicación   (por defecto: python)
#   EVAL_PY = intérprete del entorno AISLADO de Ragas    (por defecto: evaluation/.venv-ragas/bin/python)
set -euo pipefail
cd "$(dirname "$0")/.."
APP_PY="${APP_PY:-python}"
EVAL_PY="${EVAL_PY:-evaluation/.venv-ragas/bin/python}"
export PYTHONPATH="src:."
export RAGAS_DO_NOT_TRACK=true

mkdir -p results && find results -mindepth 1 -delete
echo "== 1. Índice vacío + ingesta de A y B (desde data/raw)"
$APP_PY -m evaluation.run rebuild
echo "== 2. Calibración SOLO con validación (umbral + prompt) → selection.json"
$APP_PY -m evaluation.run calibrate
echo "== 3. Ragas sobre validación (entorno aislado)"
$EVAL_PY evaluation/ragas_eval.py results/validation
echo "== 4. Umbrales de regresión desde validación → thresholds.json (antes de ver el test)"
$APP_PY -m evaluation.run thresholds
echo "== 5. Test con la selección congelada: configuración A y B"
$APP_PY -m evaluation.run test --config A
$APP_PY -m evaluation.run test --config B
echo "== 6. Ragas sobre el test (mismo evaluador para A y B)"
$EVAL_PY evaluation/ragas_eval.py results/test_A
$EVAL_PY evaluation/ragas_eval.py results/test_B
echo "== 7. Informe comparativo + control de regresiones"
$APP_PY -m evaluation.report > /dev/null
cat results/report.md
if [ "${SKIP_REGRESSION:-0}" != "1" ]; then $APP_PY -m evaluation.regression results/test_A; fi
