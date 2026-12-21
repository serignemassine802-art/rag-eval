# Revisión manual de respuestas (ejecución real, 21/12/2026)

Revisor: autor del proyecto. Las respuestas se han leído contra el documento fuente, con el criterio de CRITERIOS.md (§4) y comparándolas con la puntuación de Ragas. Las respuestas y las trazas proceden de `results/test_A/answers.jsonl`, `results/test_B/answers.jsonl` y `ragas.jsonl`.

| id | Config | Pregunta (resumen) | Veredicto manual | §4 automático | Faithfulness | Relevancy | ¿De acuerdo con Ragas? |
|---|---|---|---|---|---|---|---|
| t02 | A | Recargo si la cuota se paga después del día 15 | Correcta y fiel | correcta | **0.00** | 0.88 | **No**: falso negativo del evaluador |
| t13 | A | Descuento de socio en tienda + precio pádel (2 docs) | Correcta, completa, cita ambas fuentes | correcta | 1.00 | 0.82 | Sí |
| t14 | A | Inscripción al torneo + ventaja de voluntarios (2 docs) | Correcta y fiel | correcta | 1.00 | 0.83 | Sí (se detectó un fallo al extraer citas, ver abajo) |
| t08 | A / B | Requisitos para volver tras conmoción | A: correcta. B: abstención incorrecta | A sí / B no | 1.00 (A) | 0.79 (A) | Sí (en B no aplica: abstención) |
| t15 | A | Precio del parking (sin respuesta) | Rechazo correcto | rechazo correcto | — | — | No aplica (excluida) |
| t19 | A | ¿Se puede pagar con Bizum? (sin respuesta) | Rechazo correcto | rechazo correcto | — | — | No aplica (excluida) |

## Detalle

**t02 (A): Ragas se equivoca.** La respuesta fue: «Si el recibo se devuelve y la cuota se abona después del día 15, se aplica un recargo del 10 % sobre la cuota de ese mes [cdb-01]». Coincide casi palabra por palabra con la línea 18 de `cdb-01`, que está en el contexto recuperado (score 0.76). Aun así, Faithfulness da 0.0. Lo más probable es que el evaluador (`gemini-3.1-flash-lite`) descompusiera la frase condicional en afirmaciones y no lograra verificarlas. El juicio manual (fiel) prevalece. Por eso la media de faithfulness de A (0.93) está penalizada por un único fallo del evaluador, y por eso el umbral de regresión no se fija en 1.0, sino con margen.

**t13 (A y B).** Es una pregunta multi-documento. Las dos configuraciones recuperaron `cdb-10` y `cdb-03` y citaron cada dato con su fuente. P@5 = 0.40 y R@5 = 1.00, que es el máximo posible con 2 documentos relevantes y k = 5.

**t14 (A): fallo del sistema detectado en la revisión.** El modelo agrupó dos citas en un solo corchete: `[cdb-09, cdb-07]`. El analizador de citas solo reconocía `[cdb-xx]`, así que en `sources` solo figura `cdb-09`. Ninguna métrica cambia por ello: la recuperación se mide sobre los documentos recuperados (R@5 = 1.0) y §4 exige citar al menos un documento relevante. Lo que sí queda incompleta es la lista de fuentes que se muestra al usuario. **Corregido después de la ejecución**: `_CITE_GROUP` en `src/brisarag/pipeline.py`, con el test `test_parse_response_grouped_citations`. Los resultados guardados se conservan tal como salieron de la ejecución real.

**t08 (B): la abstención incorrecta tiene una causa clara.** Con fragmentos de 1200 caracteres, el mejor fragmento de `cdb-05` obtiene una similitud de 0.667. Queda por debajo del umbral 0.6861, que se calibró en validación con la configuración A, y el sistema se abstiene sin llamar al LLM. A t02 en B le ocurre lo mismo (0.636). Los fragmentos grandes diluyen el embedding, de modo que el umbral calibrado para A resulta demasiado estricto para B. Esta es la causa principal de que B sea peor en exactitud (0.86 frente a 1.00).

**t15 y t19 (A): los rechazos son correctos, pero el margen es pequeño.** La similitud máxima fue de 0.685 y 0.683, a solo 0.001–0.003 del umbral (0.6861). Los rechazos son correctos, pero con preguntas parecidas el sistema podría intentar responder; en ese caso el prompt v1 tiene una segunda barrera (`NO_HAY_EVIDENCIA`). Lo anotamos como un riesgo de robustez: con más datos de validación convendría recalibrar.

## Conclusiones de la revisión

1. Ragas coincide con el juicio manual en 3 de los 4 casos evaluables revisados. El desacuerdo (t02) es un falso negativo del evaluador, lo que refuerza la necesidad de revisión manual y de usar umbrales con margen.
2. El evaluador final es el mismo modelo que el generador (`gemini-3.1-flash-lite`), así que existe un riesgo de sesgo de autoevaluación. Ver README, sección «Limitaciones».
3. La revisión encontró un fallo real (citas agrupadas). Ya está corregido y tiene su test.
