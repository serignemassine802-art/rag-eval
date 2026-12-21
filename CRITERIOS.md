# Criterios de corrección (fijados antes de ejecutar el test)

Este archivo se escribió y se subió al repositorio **antes** de la primera ejecución sobre el conjunto de test. Su historial de git lo demuestra. Las reglas no se cambian después de ver los resultados del test. Si hubiera que cambiarlas, se haría en un commit aparte, se explicaría el motivo y se volvería a ejecutar todo, también la calibración.

## 1. Conjuntos de datos

| Conjunto | Archivo | Respondibles | Sin respuesta | Uso |
|---|---|---|---|---|
| Validación | `data/eval/validation.jsonl` | 7 | 3 | Elegir el prompt y el umbral de similitud, y fijar los umbrales de regresión |
| Test | `data/eval/test.jsonl` | 14 | 6 | Solo para medir. Nunca se usa para ajustar nada |

- Las preguntas de validación y de test son distintas (`tests/test_data.py` lo comprueba).
- Ni las preguntas ni las respuestas esperadas se indexan. Solo se ingiere `data/raw/` (`tests/test_ingest.py` lo comprueba).
- Las preguntas sin respuesta tratan temas que no aparecen en ningún documento: parking, presidente, sauna, socios mayores de 65 años, Bizum, títulos de liga, yoga, teléfono y estudiantes universitarios. Hay un test que lo comprueba.

## 2. Recuperación (por documento, k = 5)

Se recuperan los 5 fragmentos más similares. Cada fragmento se asigna a su documento.

- **precision@5** = (nº de documentos relevantes **distintos** entre los 5 fragmentos) / **5**.
  - El denominador es k = 5, fijo. Si dos fragmentos son del mismo documento relevante, el documento cuenta como **un** acierto y el segundo fragmento ocupa un hueco sin sumar.
  - Con un solo documento relevante, el máximo posible es 1/5 = 0,20. El informe muestra también el máximo alcanzable.
- **recall@5** = (nº de documentos relevantes distintos recuperados) / (nº de documentos relevantes de la pregunta).
  - El denominador es el número de documentos de referencia: 1 o 2 por pregunta.
- La media se calcula **solo sobre las 14 preguntas respondibles** (14 en el denominador).
- **No se calcula recall en las preguntas sin respuesta**, porque no tienen documentos relevantes y el denominador sería 0. Se miden aparte con la tasa de rechazo correcto.

## 3. Rechazo y abstención

El sistema se abstiene en dos casos:
1. Ningún fragmento supera el umbral de similitud `MIN_SIMILARITY` (elegido en validación). En ese caso no se llama al LLM.
2. El LLM responde con la marca `NO_HAY_EVIDENCIA`.

| Métrica | Definición | Denominador |
|---|---|---|
| Rechazo correcto | Se abstiene en una pregunta sin respuesta | 6 preguntas sin respuesta del test |
| Respuesta inventada | Responde (no se abstiene) a una pregunta sin respuesta | 6 |
| **Abstención incorrecta** (se cuenta aparte) | Se abstiene en una pregunta respondible | 14 respondibles |

## 4. Corrección de la respuesta (regla determinista)

Una respuesta a una pregunta respondible es **correcta** solo si se cumplen las tres condiciones:
1. No es una abstención.
2. Contiene **todos** los grupos de `must_include`. Cada grupo es una lista de variantes aceptadas y basta con una. Antes de comparar se pasa todo a minúsculas y se quitan las tildes.
3. Cita entre corchetes al menos un documento de `relevant_docs`, por ejemplo `[cdb-03]`.

Una cita a un documento que no estaba entre los fragmentos recuperados es una **cita inválida**. Se cuenta como fallo de formato y se elimina de las fuentes.

## 5. Generación con Ragas (0.4.3, entorno aislado `eval/`)

- **Faithfulness**: mide si las afirmaciones de la respuesta están apoyadas por los fragmentos recuperados. Se llama a `Faithfulness.ascore(user_input, response, retrieved_contexts)` y se lee `.value`.
- **Response Relevancy**: mide si la respuesta contesta a la pregunta. Se calcula con `AnswerRelevancy`, que usa un LLM evaluador y embeddings inicializados.
- Faithfulness **no demuestra** que la respuesta sea correcta: una respuesta fiel a un fragmento equivocado puede puntuar 1. Por eso la corrección se mide aparte (§4) y con revisión manual (§7).
- **No evaluables**: se registran con su motivo y nunca cuentan como acierto ni como 0:
  - `abstencion`: el sistema no respondió, así que no hay nada que evaluar.
  - `contexto_vacio`: no hay fragmentos recuperados.
  - `error_evaluador`: hubo una excepción o un timeout del LLM evaluador.
  - `nan`: la métrica devolvió NaN o un valor fuera de [0, 1].
- **Cobertura** = evaluadas / elegibles. Elegibles son todas las respuestas no abstenidas. La media de cada métrica se calcula **solo sobre las evaluadas** y siempre se muestra junto a su cobertura.

## 6. Comparación de configuraciones

- Solo cambia una variable: `CHUNK_SIZE` (A = 300 caracteres, B = 1200 caracteres). El solapamiento, el prompt, el umbral, los modelos, el test y el evaluador son los mismos en las dos.
- El prompt y `MIN_SIMILARITY` se eligen **solo con validación** y con la configuración A, antes de ejecutar el test. Después se congelan en `results/selection.json`.

## 7. Revisión manual

Se revisan al menos 5 respuestas del test a mano: 3 respondibles (una de ellas con varios documentos) y 2 sin respuesta. Para cada una se anota si es correcta, si es fiel al contexto y si hay discrepancias con Ragas. Está en `results/manual_review.md`.

## 8. Control de regresiones

Los umbrales se calculan **con los resultados de validación** de la configuración elegida, restando un margen. Se guardan en `results/thresholds.json` antes de ejecutar el test.

| Métrica | Umbral |
|---|---|
| recall@5 medio | ≥ valor en validación − 0,15 |
| Exactitud (§4) | ≥ valor en validación − 0,20 |
| Rechazo correcto | ≥ valor en validación − 0,34 (una pregunta de 3) |
| Faithfulness media | ≥ valor en validación − 0,15 |
| Cobertura Ragas | ≥ 0,80 |
| Abstenciones incorrectas | ≤ 2 |

Además, ningún umbral puede quedar por debajo de un mínimo fijo: recall ≥ 0,60, exactitud ≥ 0,50, rechazo ≥ 0,50 y faithfulness ≥ 0,60. `tests/test_regression.py` comprueba con resultados degradados de prueba que el control **falla** cuando debe fallar.
