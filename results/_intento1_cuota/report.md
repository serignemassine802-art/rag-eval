# Informe de evaluación — RAG Club Deportivo Brisamar

Única variable cambiada: **CHUNK_SIZE** A = 300 vs B = 1200 caracteres (solape 50, prompt `v1`, MIN_SIMILARITY = 0.6861, top-k = 5).

Modelos: generación `gemini-3.1-flash-lite`, embeddings `gemini-embedding-001` (768 dim), evaluador `gemini-3-flash-preview` + `gemini-embedding-001`. Ragas 0.4.3, langchain-community 0.3.31. Commit `5359045`.

Selección congelada en validación (2026-12-21T11:06:12+00:00): prompt `v1`, umbral 0.6861. Umbrales de regresión fijados en validación (2026-12-21T11:10:52+00:00).

## Tabla comparativa (conjunto de test: 14 respondibles + 6 sin respuesta)

| Métrica | A | B | B vs A |
|---|---|---|---|
| precision@5 (docs distintos / 5) | 0.23 | 0.23 | = |
| recall@5 (docs distintos / docs relevantes) | 1.00 | 1.00 | = |
| Exactitud (criterio §4, /14) | 1.00 | 0.86 | ▼ peor |
| Rechazo correcto (/6 sin respuesta) | 1.00 | 1.00 | = |
| Abstenciones incorrectas (nº, /14) | 0 | 2 | ▼ peor |
| Faithfulness media (sobre evaluadas) | — | — | = |
|   cobertura Faithfulness | 0.00 | 0.00 | = |
| Response Relevancy media | — | — | = |
|   cobertura Response Relevancy | 0.00 | 0.00 | = |
| Latencia p50 (s) | 14.77 | 14.20 | ▲ mejor |
| Latencia p95 (s) | 16.61 | 17.09 | ▼ peor |
| Coste RAG total (USD, tarifa de pago) | 0.002621 | 0.003970 | ▼ peor |
| Coste evaluador total (USD, aparte) | 0.001228 | 0.00 | ▲ mejor |

Máximo alcanzable de precision@5 (por documentos relevantes / 5): 0.23.

## Fallos y cobertura — test_A

- Respuestas incorrectas (§4): ninguna
- Abstenciones incorrectas: ninguna
- Respuestas inventadas a preguntas sin respuesta: ninguna
- Citas inválidas: ninguna
- Errores del sistema: ninguno
- faithfulness: evaluadas 0/14 elegibles (cobertura 0 %); no evaluables: {'error_evaluador': 14}; abstenciones excluidas: 6
- answer_relevancy: evaluadas 0/14 elegibles (cobertura 0 %); no evaluables: {'error_evaluador': 14}; abstenciones excluidas: 6
- Tokens RAG: {'gen_input': 7537, 'gen_output': 491, 'embed_input': 0} · tokens evaluador (separados): {'input': 699, 'output': 293}
- **Control de regresiones**: FALLA → faithfulness: sin valor (no evaluable) — mínimo 0.85; cobertura Ragas: 0.0 < 0.8

## Fallos y cobertura — test_B

- Respuestas incorrectas (§4): t02, t08
- Abstenciones incorrectas: t02, t08
- Respuestas inventadas a preguntas sin respuesta: ninguna
- Citas inválidas: ninguna
- Errores del sistema: ninguno
- faithfulness: evaluadas 0/12 elegibles (cobertura 0 %); no evaluables: {'error_evaluador': 12}; abstenciones excluidas: 8
- answer_relevancy: evaluadas 0/12 elegibles (cobertura 0 %); no evaluables: {'error_evaluador': 12}; abstenciones excluidas: 8
- Tokens RAG: {'gen_input': 13558, 'gen_output': 387, 'embed_input': 0} · tokens evaluador (separados): {'input': 0, 'output': 0}
- **Control de regresiones**: FALLA → faithfulness: sin valor (no evaluable) — mínimo 0.85; cobertura Ragas: 0.0 < 0.8

## Detalle por pregunta (A)

| id | resp. | abst. | fuentes | P@5 | R@5 | correcta |
|---|---|---|---|---|---|---|
| t01 | sí | no | cdb-01 | 0.20 | 1.00 | sí |
| t02 | sí | no | cdb-01 | 0.20 | 1.00 | sí |
| t03 | sí | no | cdb-02 | 0.20 | 1.00 | sí |
| t04 | sí | no | cdb-02 | 0.20 | 1.00 | sí |
| t05 | sí | no | cdb-03 | 0.20 | 1.00 | sí |
| t06 | sí | no | cdb-03 | 0.20 | 1.00 | sí |
| t07 | sí | no | cdb-04 | 0.20 | 1.00 | sí |
| t08 | sí | no | cdb-05 | 0.20 | 1.00 | sí |
| t09 | sí | no | cdb-05 | 0.20 | 1.00 | sí |
| t10 | sí | no | cdb-06 | 0.20 | 1.00 | sí |
| t11 | sí | no | cdb-07 | 0.20 | 1.00 | sí |
| t12 | sí | no | cdb-08 | 0.20 | 1.00 | sí |
| t13 | sí | no | cdb-10, cdb-03 | 0.40 | 1.00 | sí |
| t14 | sí | no | cdb-09 | 0.40 | 1.00 | sí |
| t15 | no | sí | — | — | — | — |
| t16 | no | sí | — | — | — | — |
| t17 | no | sí | — | — | — | — |
| t18 | no | sí | — | — | — | — |
| t19 | no | sí | — | — | — | — |
| t20 | no | sí | — | — | — | — |
