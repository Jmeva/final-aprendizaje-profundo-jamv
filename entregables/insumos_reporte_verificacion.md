# Insumos para el reporte de verificación (entregable 3)

Material de apoyo para redactar los entregables 3, 4 y 5. **No es un entregable**: reúne lo que ya está documentado en la bitácora (`verificacion/verificacion.ipynb`), en el notebook del proyecto y en la transcripción, con la ubicación de la evidencia. El texto final lo escribe el autor.

Lo que pide el entregable 3 (`docs/ProyectoColaboracionIA.pdf`):
- (a) verificar que el protocolo pedido se cumplió (semillas, splits, factor único);
- (b) revisar el código en los puntos críticos (pérdida, `model.eval()` y `no_grad`, normalización solo con train);
- (c) contrastar al menos un resultado contra la predicción teórica;
- documentar al menos dos errores, decisiones cuestionables o correcciones al agente.

---

## 1. Inventario de verificaciones por requisito

Las secciones son de la bitácora salvo que se indique otra cosa. Todas tienen celda de código ejecutada y un "Resultado observado" escrito después de ejecutar.

### (a) Protocolo: semilla, split y factor único

| Qué se revisó | Cómo | Resultado | Dónde |
|---|---|---|---|
| Reproducibilidad con semilla fija | Dos entrenamientos con semilla 1234, en MPS y en CPU | Idénticos dentro de cada dispositivo; MPS ≠ CPU → todo corre en MPS | 1 |
| Reproducibilidad entre kernels | Repetir una corrida del proyecto en el kernel de la bitácora | Historial idéntico al guardado (fases 4, 5, 6 y 7) | 8.4, 13, 15, 17.5 |
| Split 54k/6k | Disjunto, cubre los 60k, idéntico al de la Tarea 5 | OK | 5.1, 9.4 |
| Mismo split, pesos iniciales y orden de lotes entre configuraciones | Comparar índices, pesos iniciales y orden de los minibatches | Idénticos | 5.6, 6.2, 9.4–9.5 |
| Factor único en cada experimento | `diferencias_entre_configuraciones` campo por campo | Solo cambia el factor declarado (grid: wd; MNIST→Fashion: dataset; N; aumento; dropout) | 8.2, 13, 15, 16, 17.1 |
| Subconjuntos de N | Tamaño, N/10 por clase, anidados, solo de train, deterministas | OK | 5.3 |
| Test usado una sola vez | Revisión estática: solo la celda 11.2 usa el test, después de todo el entrenamiento; la reejecución dio resultados idénticos | OK | 20.1, 20.5, 21.1 |

### (b) Código en los puntos críticos

| Punto crítico | Cómo | Resultado | Dónde |
|---|---|---|---|
| Pérdida correcta | `CrossEntropyLoss` sobre logits contra −log softmax a mano; el modelo no tiene softmax | Coinciden (4.931520) | 6.1, 6.3 |
| `model.eval()` y `no_grad` en evaluación | Ganchos en todos los forwards de entrenamiento y evaluación | Entrenamiento: `training=True` con gradientes; evaluación: `training=False`, sin gradientes | 6.4, 17.3 |
| Normalización solo con train | Calcular constantes en 60k, 54k y 6k | Las de la Tarea 5 incluyen validación (60k); el proyecto usa las de los 54k | 2, 5.2 |
| Dropout antes de la última capa y apagado en evaluación | Cargar `DeepMLP` del notebook de clase; inspeccionar la red del proyecto | `DeepMLP([512], 0.5)` **no agrega ningún dropout**; la red del proyecto lo tiene después de la ReLU y antes de `Linear(512, 10)`, y en `eval()` es la identidad | 3, 6.1, 17.2 |
| Aumento solo en train | Leer dos veces el mismo ejemplo con y sin aumento; revisar los cargadores de validación y train limpio | Con aumento, las lecturas difieren y la etiqueta no cambia; validación es fija y el aumento no llega a ella | 5.5, 15 |
| ECE | Casos sintéticos, implementación independiente y la de la Tarea 5 | Coincide (~1e-9) | 6.6, 9.5, 10 |
| Diagramas de confiabilidad | Bins que suman el total y reproducen el ECE y su signo | OK en validación y en test | 19, 20.5 |
| Mover código a `src/` | Comparar antes/después bit a bit | Datos, historiales y pesos idénticos | 7 |
| Tablas de cierre | Cada valor contra su fuente (historiales por época, tabla 10.3, resumen de test) | Ver sección 21 | 21.2 |

### (c) Contraste de resultados contra la predicción teórica

- La tabla `resultados/fase10_prediccion_contra_resultado.csv` (notebook, 12.3) pone cada predicción de la especificación, **citada textual**, junto a los números observados. La bitácora (21.3) comprueba que las 13 citas aparecen literalmente en el PDF congelado y que los 78 números citados salen de los CSV o de los historiales.
- El veredicto del autor está en la columna `veredicto` (12.3): 6 se cumplen, 6 en parte y 1 no se cumple (fila 9: aumento con N=2000).

---

## 2. Errores del agente y correcciones (la profesora pide al menos dos)

| # | Fase | Qué pasó | Quién lo detectó | Corrección | Evidencia |
|---|---|---|---|---|---|
| E1 | 2 | El agente escribió el "Resultado observado" **antes de ejecutar** y dos cifras no coincidían con las salidas: el rango de ejemplos por clase (real: 5,348–5,434) y la diferencia entre la ruta PIL y la vectorizada (real: idénticas bit a bit, no "del orden de 1e-7"). Antes había escrito "8 archivos .gz" por dataset (son 4). | El agente, al revisar | Cifras corregidas y regla permanente: el "Resultado observado" se escribe solo después de ejecutar | Transcripción, primer corte: "Error mío, corregido" y "Corrijo dos cifras"; bitácora 4 y 5 |
| E2 | Plan | El agente no señaló que "los hiperparámetros de arriba" de la especificación (30 épocas, lote 128) no coinciden con el ejercicio de pocos datos de la Tarea 5 (40 épocas, lote 64) | **El autor** | Se adoptó 40 épocas y lote 64, documentado como interpretación en el plan, con la limitación de que las actualizaciones crecen con N | Transcripción, primer corte: "Tienes razón en que debí señalar la discrepancia"; plan de trabajo, tabla de decisiones |
| E3 | 3 | Una prueba de la bitácora falló porque el agente pasó `0.0` por posición a `MLP`, cuyo primer parámetro es `dimension_entrada`. El error estaba en la prueba, no en el proyecto | El agente | Argumentos nombrados | Transcripción, primer corte: "Mi prueba estaba mal, no el proyecto" |
| E4 | 4 | Al comparar con la Tarea 5, el agente solo contrastó contra las **salidas guardadas**, no contra el **texto** de interpretación | **El autor** ("¿verificaste esto?") | Nueva comparación de tres versiones: 16 de 30 cifras del texto de la Tarea 5 no coinciden con sus propias salidas | Bitácora 9.7 |
| E5 | 5 | Observaciones escritas de memoria con **cuatro cifras equivocadas** (por ejemplo, rango de oscilación "1.2 a 1.3 pp" en lugar de 1.2–1.7, y "séptimo lugar por ECE" en lugar de octavo) | El agente, al contrastar con los datos | Cifras corregidas en la celda de observaciones de la sección 7 | Transcripción, cuarto/quinto corte: "Encontré cuatro cifras equivocadas" |
| E6 | 5 | El límite superior del umbral de empate se pasó como 0.91 pp, restando valores **ya redondeados**; sin redondear es 0.92 pp. Lo mismo con "−0.11 pp" (real −0.12) | El agente, al ejecutar la celda 7.6 | El autor corrigió su texto; las comparaciones usan valores sin redondear | Transcripción, quinto corte: "Corrección a tu texto (error mío)"; bitácora 14 |
| E7 | 6 | En las gráficas, la leyenda tapaba una curva y el eje logarítmico de pérdida casi no tenía etiquetas | El agente, al revisar las figuras | Corregido en `src/graficas.py` | Transcripción, quinto corte: "Hay dos problemas de legibilidad" |
| E8 | 8 | En las observaciones de calibración: conteos equivocados (10 y 6 en lugar de 8 y 4) y la fracción de MNIST en el último bin dada como "92–98%" (real 84.5–98.2%; 91.0–98.2% con SGD+momentum y Adam y 84.5–86.0% con SGD) | El agente, al revisar la interpretación del autor | Corregido en las observaciones y avisado al autor | Transcripción: "Corregí mi error: en la bitácora (sección 10.4)"; bitácora 19 |
| E9 | 6–9 | Fallas de código menores: faltaba `import numpy as np` en el notebook y `import json` en el ejecutor por secciones; uso de `eval` para leer salidas guardadas | El agente | Imports agregados; `eval` → `ast.literal_eval` | `verificacion/ejecutar_seccion.py`; bitácora 14 y 19 |
| E10 | 10 | En la verificación de las tablas de cierre: (1) concatenó historiales sin reiniciar el índice y la búsqueda de la última época falló; (2) aplicó una corrección de ruta a la celda equivocada; (3) la comparación de citas marcó como no textual una frase que cruza de página (el pie del PDF queda en medio). Las tablas del proyecto estaban bien; fallaba la verificación | El agente, al ejecutar la bitácora | Índice reiniciado, ruta en la celda correcta, pie de página quitado antes de comparar | Bitácora 21, "Errores del agente en esta sección" |

**Patrón común (para la reflexión):** E1, E5, E6 y E8 son cifras escritas de memoria o con valores redondeados. El código casi nunca estaba mal; lo que fallaba era el texto que lo resumía. Por eso las reglas: observaciones solo después de ejecutar, y comparaciones sin redondear.

---

## 3. Decisiones cuestionables y correcciones marcadas a la especificación

| Decisión | Por qué es discutible | Cómo se resolvió | Dónde |
|---|---|---|---|
| Normalizar con los 54k (la Tarea 5 usa los 60k) | Cambia la referencia de calibración | Control (bitácora 9): el cambio de constantes no explica las diferencias con la Tarea 5. Se mantuvo 54k | Bitácora 2, 9; plan |
| **Corrección:** regla de empate para la ganadora del grid | La especificación decía "por val_acc", pero Adam wd=1e-4 ganaba por 0.05 pp, dentro del ruido entre épocas | Empate a <0.4 pp → menor val_loss → SGD+momentum wd=1e-3. Decidida después de ver la fase 5, marcada como corrección; robusta al umbral en (0.18, 0.92] pp | Notebook 7.6; bitácora 14 |
| Exploración con Adam wd=1e-4 como base (fases 6–7) | Podía tentar a cambiar la regla después de ver resultados | Se exploró y **no** se cambió la regla; las conclusiones de las fases 6–7 son iguales con ambas bases | Bitácora 18 |
| Extensión diagnóstica (80 épocas, rotación ±5°/0°) | Fuera de la especificación | Marcada como extensión; no cambia la receta ni la base | Notebook 8.7; plan |
| **Corrección:** evaluar en test también la receta final de N=2000 | La especificación pide test solo con la ganadora | Decidida **antes** de ver el test; Adam wd=0 + dropout no se evalúa | Notebook 11; plan |
| Épocas fijas en pocos datos | Las actualizaciones crecen con N (320 / 1,280 / 6,280) y el weight decay actúa menos con pocas actualizaciones | Documentada como limitación | Plan; notebook 12.1 (columna `actualizaciones`) |

---

## 4. Insumos para la reflexión (entregable 5): quién aportó qué

Hechos de la transcripción. La valoración la escribe el autor.

- **Lo anticipó el autor en la especificación:** la trampa de `DeepMLP` (dropout que no se aplica con una sola capa oculta), confirmada en la bitácora 3; la fuga por normalización; que el aumento no llegue a validación; subconjuntos anidados y balanceados.
- **Preguntas del autor que llevaron a una revisión:**
  - cómo se mide train_acc (bitácora 9.6);
  - si se verificó el texto de la Tarea 5 (9.7);
  - el patrón no monótono del ECE (10);
  - la forma de U de la val_loss en Adam (11);
  - la regla de selección (14);
  - las hipótesis de rotación y épocas del aumento (16);
  - la exploración con Adam (18).
- **Aportes del agente:**
  - instrumentación (normas, signo de la calibración, train limpio en `eval()`);
  - verificaciones bit a bit (reproducibilidad, refactorización, aislamiento del test);
  - control experimental de la normalización (9);
  - revisión numérica de las interpretaciones del autor.

---

## 5. Archivos de evidencia

- Bitácora: `verificacion/verificacion.ipynb` (índice al inicio; secciones 1–21).
- Ejecutor por secciones: `verificacion/ejecutar_seccion.py`.
- Referencias para comparar: `verificacion/referencias/`.
- Notebook: `notebooks/proyecto_final.ipynb` (observaciones e interpretaciones por sección; cierre en la 12).
- Resultados: `resultados/*.csv` (fases 4–10).
- Plan y decisiones: `docs/plan_de_trabajo.md`.
- Transcripción: `entregables/2_transcripcion_completa.md` (generada a partir del registro en `transcripcion/`).
