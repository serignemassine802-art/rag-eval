# RAG con evaluación y tests desde el inicio — Club Deportivo Brisamar (ficticio)

Un RAG pequeño en **Python + PostgreSQL/pgvector**. Responde preguntas sobre 10 documentos ficticios de un club deportivo, cita sus fuentes y **se abstiene cuando no hay evidencia**. La evaluación **reconstruye todo desde los documentos en bruto y un índice vacío**. Mide **recuperación** y **generación** por separado, compara dos configuraciones que solo cambian en una variable y aplica un **control de regresiones** que falla cuando debe fallar.

Todo funciona gratis: la capa gratuita de Gemini para generación, embeddings y evaluador, Langfuse Cloud en su plan gratuito y GitHub Actions.

**Resultados:** [`results/report.md`](results/report.md) (tabla comparativa, fallos y cobertura) · [`results/manual_review.md`](results/manual_review.md) · [`CRITERIOS.md`](CRITERIOS.md) (reglas fijadas antes del test).

## Arquitectura

```
data/raw/*.md ──► ingest (parse + fragmentación + hash) ──► embeddings ──► PostgreSQL/pgvector
                                                                       (un índice por configuración)
pregunta ──► embedding ──► top-5 por coseno (búsqueda exacta) ──► ¿mejor similitud ≥ MIN_SIMILARITY?
                                    │ no ─► abstención (sin llamar al LLM)
                                    └ sí ─► LLM con prompt versionado ─► respuesta con [cdb-xx] o NO_HAY_EVIDENCIA
                                                                           └► Langfuse: respuesta, fuentes, latencia, tokens, coste
```

| Pieza | Archivo |
|---|---|
| Configuración por entorno + registro de versiones | `src/brisarag/config.py` |
| Clientes LLM/embeddings (API compatible con OpenAI → Gemini), límite de RPM y reintentos 429/5xx | `src/brisarag/llm.py` |
| Esquema pgvector (`documents`, `chunks`, `index_meta`) | `src/brisarag/db.py` |
| Ingesta idempotente: hash por documento y por fragmento, sin duplicados | `src/brisarag/ingest.py` |
| Búsqueda vectorial exacta por coseno | `src/brisarag/retrieve.py` |
| Prompts versionados (`v1`, `v2`) y marca de abstención | `src/brisarag/prompts.py` |
| Consulta completa con fuentes, citas inválidas y rechazo | `src/brisarag/pipeline.py` |
| Langfuse (trazas `rag-query` separadas de `ragas-evaluator`) | `src/brisarag/tracing.py`, `evaluation/ragas_eval.py` |

Los modelos se eligen con variables de entorno (`GEN_MODEL`, `EMBED_MODEL`, `EVAL_MODEL`, `EVAL_EMBED_MODEL`). Las versiones de los modelos, las librerías y el commit se guardan en `index_meta`, `results/*/run_meta.json` y `results/*/ragas_meta.json`.

| Uso | Modelo | Precio de pago (USD / 1M tokens) usado para el coste equivalente |
|---|---|---|
| Generación | `gemini-3.1-flash-lite` | entrada 0,25 · salida 1,50 |
| Embeddings | `gemini-embedding-001` (768 dimensiones) | entrada 0,15 |
| Evaluador Ragas | `gemini-3-flash-preview` + `gemini-embedding-001` | entrada 0,50 · salida 3,00 |

En la capa gratuita el coste real es 0. El coste se calcula con la tarifa de pago (fuente: ai.google.dev/gemini-api/docs/pricing, diciembre de 2026) y se envía a Langfuse en `cost_details`, así que no depende de que Langfuse reconozca el modelo. Si el modelo cambia, se actualizan las variables `PRICE_*`. Los modelos Gemini 3 facturan el razonamiento como salida: se cuenta como `total_tokens − prompt_tokens`, no solo como `completion_tokens`.

Los modelos `gemini-2.5-*` ya no están disponibles para claves nuevas (la API devuelve 404); por eso se usan `gemini-3.1-flash-lite` y `gemini-3-flash-preview`.

## Datos y evaluación

- **Documentos**: 10 documentos en `data/raw/` (cuotas, horarios, reservas, academia, lesiones, disciplina, voluntariado, datos, eventos y tienda).
- **Test**: `data/eval/test.jsonl`, con 20 preguntas: 14 respondibles (dos necesitan dos documentos) y 6 sin respuesta. Solo se usa para medir.
- **Validación**: `data/eval/validation.jsonl`, con 10 preguntas distintas (7 respondibles y 3 sin respuesta). Con ella se eligen el **prompt** y el **umbral de similitud** y se fijan los **umbrales de regresión**.
- Las preguntas y las respuestas **no se indexan**. Hay un test que lo comprueba.
- Los criterios de corrección están en `CRITERIOS.md`. Se fijaron antes de ejecutar el test.

### Métricas

| Qué se mide | Métrica | Denominador |
|---|---|---|
| Recuperación | precision@5 por documento: documentos relevantes **distintos** entre los 5 fragmentos | k = 5. Dos fragmentos del mismo documento cuentan como un solo acierto |
| Recuperación | recall@5 por documento | Nº de documentos relevantes de la pregunta (1 o 2). Solo para las 14 respondibles |
| Rechazo | Tasa de rechazo correcto | 6 preguntas sin respuesta. **No hay recall** en estas preguntas |
| Abstención | Abstenciones incorrectas (se cuentan aparte) | 14 respondibles |
| Generación | Exactitud con regla determinista: datos clave + cita relevante | 14 respondibles |
| Generación | Ragas **Faithfulness** y **Response Relevancy** (`AnswerRelevancy`) | Respuestas evaluadas, siempre junto a su **cobertura** |

Los errores del evaluador, el contexto vacío y los valores NaN se registran como **no evaluables**, con su motivo. **Nunca** cuentan como aciertos. Faithfulness mide el apoyo en el contexto, pero **no** demuestra que la respuesta sea correcta. Por eso la exactitud y la revisión manual se miden aparte.

### Ragas aislado

El evaluador se ejecuta en un entorno separado, `evaluation/.venv-ragas`, con **ragas==0.4.3** y **langchain-community==0.3.31**. El resto de dependencias está bloqueado en `evaluation/requirements-ragas.lock`, y el entorno de la aplicación en `requirements.lock`. Las métricas salen de `ragas.metrics.collections`:
- `Faithfulness(llm=...)`, llamando a `ascore(user_input, response, retrieved_contexts)` y leyendo `.value`.
- `AnswerRelevancy(llm=..., embeddings=...)`, con el evaluador y los embeddings inicializados por `llm_factory` y `embedding_factory`.

El consumo de tokens del evaluador se mide aparte, con un *hook* HTTP, y se registra en trazas `ragas-evaluator` separadas de las trazas del RAG.

## Resultados de la ejecución real (21/12/2026)

La ejecución real se hizo en **Google Colab** (gratis) con `scripts/colab_eval.sh`:
- PostgreSQL 16 + pgvector vacío.
- `pytest`: 44 tests pasados.
- `pytest -m llm`: 2 pasados.
- Después: reconstrucción → calibración → test A/B → Ragas → informe → regresión.

GitHub Actions no se pudo usar porque la cuenta está bloqueada por un problema de facturación de GitHub. Los flujos siguen en `.github/workflows/` para quien quiera reproducirlo allí.

| Métrica | A (300) | B (1200) |
|---|---|---|
| precision@5 / recall@5 | 0.23 / 1.00 | 0.23 / 1.00 |
| Exactitud (/14) | **1.00** | 0.86 |
| Rechazo correcto (/6) | 1.00 | 1.00 |
| Abstenciones incorrectas | 0 | 2 (t02, t08) |
| Faithfulness / cobertura | 0.93 / 100 % | 1.00 / 100 % (12 elegibles) |
| Response Relevancy | 0.89 | 0.90 |
| Latencia p50 / p95 (s) | 14.8 / 16.6 | 14.2 / 17.1 |
| Coste RAG / coste evaluador (USD) | 0.0026 / 0.02 | 0.0040 / 0.02 |

Ganadora: **A**. Con fragmentos grandes, la similitud del mejor fragmento baja (dilución) y el umbral calibrado provoca abstenciones incorrectas en B. Control de regresiones sobre A: **PASA** (`results/regression_A.txt`). Detalle completo en [`results/report.md`](results/report.md) y en la revisión manual de 6 respuestas en [`results/manual_review.md`](results/manual_review.md).

### Limitaciones y decisiones honestas
- **Cambio de evaluador.** En el primer intento, Ragas usó `gemini-3-flash-preview` y agotó la cuota diaria gratuita (HTTP 429). Todas las muestras del test quedaron como `error_evaluador`, con cobertura 0, y el control de regresiones **falló**, como estaba previsto. Esos resultados se guardan en [`results/_intento1_cuota/`](results/_intento1_cuota/).
- **Evaluador final.** Ragas se volvió a ejecutar sobre validación, A y B con el mismo evaluador `gemini-3.1-flash-lite`, que es **el mismo modelo que el generador**. Existe riesgo de sesgo de autoevaluación.
- **Umbrales de regresión.** Se recalcularon a partir de validación con la misma regla fija (valor − margen, con suelo) y antes de mirar el test.
- **Faithfulness puede fallar.** En t02 da 0.0 a una respuesta casi literal de la fuente (ver revisión manual). Por eso los umbrales llevan margen.
- **Tokens de embeddings.** El endpoint de embeddings de Gemini (compatible con OpenAI) no devuelve `usage`, así que esos tokens figuran como 0. Su coste real es despreciable (0.15 $/M).
- **Tokens de razonamiento.** Gemini 3 los cuenta como salida. Se contabilizan como `total − prompt`.
- **Modelos de Gemini 2.5.** No están disponibles para claves nuevas (404); se usan los de la familia 3.x.
- **Tamaño de los conjuntos.** Validación tiene 10 preguntas y test 20. Las diferencias entre A y B son indicativas, no estadísticamente significativas. Dos rechazos de A quedaron a menos de 0.003 del umbral.
- **Corrección posterior.** Después de la ejecución se corrigió la extracción de citas agrupadas `[cdb-09, cdb-07]`, que en t14 solo registró una fuente. No afecta a ninguna métrica.
- **Coste.** Se calcula con la tarifa de pago publicada, como referencia. La ejecución real se hizo en el nivel gratuito: 0 €.

## Ejecutar

### En GitHub (sin instalar nada)
1. Añade estos secretos en **Settings → Secrets and variables → Actions**: `GOOGLE_API_KEY`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` y, de forma opcional, `LANGFUSE_BASE_URL`.
2. En **Actions → eval-real → Run workflow**. El flujo hace lo siguiente:
   - Levanta PostgreSQL/pgvector **vacío**.
   - Ingiere A y B.
   - Calibra con validación.
   - Fija los umbrales.
   - Ejecuta el test con A y con B.
   - Ejecuta Ragas.
   - Genera el informe y el control de regresiones.
   - Guarda `results/` en el repositorio.
3. El flujo `ci` se ejecuta en cada push. Lanza los tests sin red y una reconstrucción completa con una **API simulada** (`tests/mock_openai_server.py`).

### En local con Docker Desktop (sin instalar Python) — recomendado
```powershell
Copy-Item .env.example .env ; notepad .env      # pega GOOGLE_API_KEY y las claves de Langfuse, guarda
docker compose -f docker-compose.eval.yml up --build --abort-on-container-exit
docker compose -f docker-compose.eval.yml down
```
El contenedor ejecuta `pytest`, `pytest -m llm`, la reconstrucción completa desde un índice vacío, la calibración, el test A/B, Ragas, el informe y el control de regresiones. Los resultados quedan en `results/`.

### En local sin Docker para la app (Windows/PowerShell)
```powershell
docker compose up -d                       # PostgreSQL + pgvector
py -3.13 -m venv .venv; .\.venv\Scripts\pip install -r requirements.lock
py -3.13 -m venv evaluation\.venv-ragas; evaluation\.venv-ragas\Scripts\pip install -r evaluation\requirements-ragas.lock
Copy-Item .env.example .env                # rellena GOOGLE_API_KEY y Langfuse
.\.venv\Scripts\pytest                     # tests sin red (excluye @pytest.mark.llm)
.\.venv\Scripts\pytest -m llm              # tests reales (gastan cuota)
bash scripts/run_all.sh                    # (Git Bash/WSL) reconstrucción + evaluación completa
```

## Tests (`pytest`)

| Archivo | Qué comprueba |
|---|---|
| `test_data.py` | 20 preguntas (14 + 6); validación distinta del test; las preguntas sin respuesta no aparecen en los documentos |
| `test_ingest.py` | Fragmentos con el tamaño correcto; **ingesta idempotente sin duplicados**; un documento modificado sustituye a sus fragmentos; ids repetidos y cabeceras mal formadas dan error; no se indexa nada de `data/eval` |
| `test_pipeline.py` | **Formato** del prompt; **fuentes** y citas inválidas; abstención por umbral **sin llamar al LLM**; marca `NO_HAY_EVIDENCIA`; **errores con respuestas simuladas** (503 con reintento, 400 que falla al momento, fallo de generación registrado) |
| `test_metrics.py` | Deduplicación por documento; denominadores; sin recall en preguntas sin respuesta; NaN, error y contexto vacío cuentan como no evaluables |
| `test_regression.py` | El control **pasa** con buenos resultados y **falla** con 7 tipos de degradación; el código de salida de la CLI es 1 |
| `test_llm_real.py` | `@pytest.mark.llm`: generación y embeddings reales. **Excluido por defecto** |

## Estructura
```
data/raw/            documentos en bruto (los únicos que se indexan)
data/eval/           test.jsonl (20) · validation.jsonl (10)
src/brisarag/        RAG
evaluation/          run.py (orquestación) · metrics.py · ragas_eval.py (entorno aislado) · report.py · regression.py
scripts/run_all.sh   reconstrucción completa en orden
tests/               pytest + servidor OpenAI simulado
results/             salida de la evaluación real (informe, selección, umbrales, respuestas, Ragas)
```
