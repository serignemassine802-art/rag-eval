# Informe de evaluación — RAG Club Deportivo Brisamar

Única variable cambiada: **CHUNK_SIZE** A = 300 vs B = 1200 caracteres (solape 50, prompt `v1`, MIN_SIMILARITY = 0.6861, top-k = 5).

Modelos: generación `gemini-3.1-flash-lite`, embeddings `gemini-embedding-001` (768 dim), evaluador `gemini-3.1-flash-lite` + `gemini-embedding-001`. Ragas 0.4.3, langchain-community 0.3.31. Commit `5359045`.

Selección congelada en validación (2026-12-21T11:06:12+00:00): prompt `v1`, umbral 0.6861. Umbrales de regresión fijados en validación (2026-12-21T11:58:14+00:00).

## Tabla comparativa (conjunto de test: 14 respondibles + 6 sin respuesta)

| Métrica | A | B | B vs A |
|---|---|---|---|
| precision@5 (docs distintos / 5) | 0.23 | 0.23 | = |
| recall@5 (docs distintos / docs relevantes) | 1.00 | 1.00 | = |
| Exactitud (criterio §4, /14) | 1.00 | 0.86 | ▼ peor |
| Rechazo correcto (/6 sin respuesta) | 1.00 | 1.00 | = |
| Abstenciones incorrectas (nº, /14) | 0 | 2 | ▼ peor |
| Faithfulness media (sobre evaluadas) | 0.93 | 1.00 | ▲ mejor |
|   cobertura Faithfulness | 1.00 | 1.00 | = |
| Response Relevancy media | 0.89 | 0.90 | ▲ mejor |
|   cobertura Response Relevancy | 1.00 | 1.00 | = |
| Latencia p50 (s) | 14.77 | 14.20 | ▲ mejor |
| Latencia p95 (s) | 16.61 | 17.09 | ▼ peor |
| Coste RAG total (USD, tarifa de pago) | 0.002621 | 0.003970 | ▼ peor |
| Coste evaluador total (USD, aparte) | 0.02 | 0.02 | ▲ mejor |

Máximo alcanzable de precision@5 (por documentos relevantes / 5): 0.23.

## Fallos y cobertura — test_A

- Respuestas incorrectas (§4): ninguna
- Abstenciones incorrectas: ninguna
- Respuestas inventadas a preguntas sin respuesta: ninguna
- Citas inválidas: ninguna
- Errores del sistema: ninguno
- faithfulness: evaluadas 14/14 elegibles (cobertura 100 %); no evaluables: ninguna; abstenciones excluidas: 6
- answer_relevancy: evaluadas 14/14 elegibles (cobertura 100 %); no evaluables: ninguna; abstenciones excluidas: 6
- Tokens RAG: {'gen_input': 7537, 'gen_output': 491, 'embed_input': 0} · tokens evaluador (separados): {'input': 58054, 'output': 4181}
- **Control de regresiones**: PASA

## Fallos y cobertura — test_B

- Respuestas incorrectas (§4): t02, t08
- Abstenciones incorrectas: t02, t08
- Respuestas inventadas a preguntas sin respuesta: ninguna
- Citas inválidas: ninguna
- Errores del sistema: ninguno
- faithfulness: evaluadas 12/12 elegibles (cobertura 100 %); no evaluables: ninguna; abstenciones excluidas: 8
- answer_relevancy: evaluadas 12/12 elegibles (cobertura 100 %); no evaluables: ninguna; abstenciones excluidas: 8
- Tokens RAG: {'gen_input': 13558, 'gen_output': 387, 'embed_input': 0} · tokens evaluador (separados): {'input': 57414, 'output': 3484}
- **Control de regresiones**: PASA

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
