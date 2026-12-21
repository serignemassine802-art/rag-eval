#!/usr/bin/env bash
# Evaluación real completa en Google Colab (gratis). Requiere GOOGLE_API_KEY (y LANGFUSE_*) en el entorno.
# Instala PostgreSQL 16 + pgvector, crea los dos entornos bloqueados con Python 3.13 y ejecuta todo.
set -euo pipefail
cd "$(dirname "$0")/.."
echo "== PostgreSQL 16 + pgvector"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq >/dev/null && apt-get install -y -qq curl ca-certificates gnupg lsb-release >/dev/null
install -d /usr/share/postgresql-common/pgdg
curl -fsSo /usr/share/postgresql-common/pgdg/apt.postgresql.org.asc https://www.postgresql.org/media/keys/ACCC4CF8.asc
echo "deb [signed-by=/usr/share/postgresql-common/pgdg/apt.postgresql.org.asc] https://apt.postgresql.org/pub/repos/apt $(lsb_release -cs)-pgdg main" > /etc/apt/sources.list.d/pgdg.list
apt-get update -qq >/dev/null && apt-get install -y -qq postgresql-16 postgresql-16-pgvector >/dev/null
(service postgresql start || pg_ctlcluster 16 main start) >/dev/null
sleep 3
su postgres -c "psql -q -c \"ALTER USER postgres PASSWORD 'postgres';\""
su postgres -c "createdb rag" 2>/dev/null || true
export DATABASE_URL=postgresql://postgres:postgres@localhost:5432/rag
export TEST_DATABASE_URL=$DATABASE_URL
echo "== Entornos bloqueados (Python 3.13): aplicación + evaluador aislado"
pip install -q uv
uv venv -q -p 3.13 .venv
uv pip install -q -p .venv/bin/python -r requirements.lock
uv venv -q -p 3.13 evaluation/.venv-ragas
uv pip install -q -p evaluation/.venv-ragas/bin/python -r evaluation/requirements-ragas.lock
export PATH="$PWD/.venv/bin:$PATH" PYTHONPATH=src:. RAGAS_DO_NOT_TRACK=true
echo "== pytest (sin llm)"; pytest
echo "== pytest -m llm"; pytest -m llm || echo "AVISO: tests llm fallidos"
APP_PY=python EVAL_PY=evaluation/.venv-ragas/bin/python SKIP_REGRESSION=1 bash scripts/run_all.sh 2>&1 | tee /tmp/run_log.txt
cp /tmp/run_log.txt results/run_log.txt
python -m evaluation.regression results/test_A | tee results/regression_A.txt || true
echo "== TERMINADO"
