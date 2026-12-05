# resultados/

Tablas y curvas de cada experimento en CSV, escritas por el notebook ([proyecto_final.ipynb](../notebooks/proyecto_final.ipynb)) al ejecutarse. Sirven para el reporte y para la verificación sin volver a entrenar. Ejecutar el notebook las sobrescribe. Los prefijos `faseN_` siguen la numeración del [plan de trabajo](../docs/plan_de_trabajo.md).

## Archivos

| Archivo | Sección del notebook | Contenido |
|---|---|---|
| [fase4_grid_mnist_resumen.csv](fase4_grid_mnist_resumen.csv), [fase4_grid_mnist_historial.csv](fase4_grid_mnist_historial.csv) | 6.4 | Calibración: grid optimizador × weight decay en MNIST (9 corridas, 30 épocas) |
| [fase5_grid_fashion_resumen.csv](fase5_grid_fashion_resumen.csv), [fase5_grid_fashion_historial.csv](fase5_grid_fashion_historial.csv) | 7.5 | Inciso (a): el mismo grid en Fashion-MNIST (9 corridas) |
| [fase6_pocos_datos_resumen.csv](fase6_pocos_datos_resumen.csv), [fase6_pocos_datos_historial.csv](fase6_pocos_datos_historial.csv) | 8.6 | Inciso (b): N ∈ {500, 2000, 10000} × {sin, con aumento} (6 corridas, 40 épocas, lote 64) |
| [fase6_extension_diagnostica_resumen.csv](fase6_extension_diagnostica_resumen.csv), [fase6_extension_diagnostica_historial.csv](fase6_extension_diagnostica_historial.csv) | 8.8 | Extensión fuera de la especificación: N=2000 con 80 épocas y con rotación ±5° / 0° (4 corridas; el resumen incluye las 2 de referencia) |
| [fase7_dropout_resumen.csv](fase7_dropout_resumen.csv), [fase7_dropout_historial.csv](fase7_dropout_historial.csv) | 9.4 | Inciso (c): dropout 0.5 sobre la receta de N=2000 y sobre Adam wd=0 (2 corridas; el resumen incluye sus referencias) |
| [fase8_calibracion_consolidada.csv](fase8_calibracion_consolidada.csv) | 10.4 | Inciso (d): tabla consolidada de las 21 corridas de Fashion-MNIST, con val_acc, ‖θ‖₂, ECE y su signo |
| [fase8_estadisticas_por_bin.csv](fase8_estadisticas_por_bin.csv) | 10.4 | Bins de los diagramas de confiabilidad en validación (5 corridas) |
| [fase9_test_resumen.csv](fase9_test_resumen.csv) | 11.5 | Test (evaluación única): val_acc contra test_acc, pérdida, ECE y signo de los 2 modelos evaluados |
| [fase9_matrices_confusion.csv](fase9_matrices_confusion.csv) | 11.5 | Matrices de confusión en test (conteos; filas = clase real) |
| [fase9_test_estadisticas_por_bin.csv](fase9_test_estadisticas_por_bin.csv) | 11.5 | Bins de los diagramas de confiabilidad en test |
| [fase10_corridas_clave.csv](fase10_corridas_clave.csv) | 12.4 | Las 7 corridas clave con su configuración completa, métricas de validación y, si existe, de test |
| [fase10_n_2000.csv](fase10_n_2000.csv) | 12.4 | Las 7 corridas con N=2000 (insumos de la recomendación) |
| [fase10_prediccion_contra_resultado.csv](fase10_prediccion_contra_resultado.csv) | 12.4 | Las 13 predicciones de la especificación (citadas textuales) junto a los números observados y su `veredicto` (Se cumple, Parcial o No se cumple) |
| [exploracion_adam_wd1e-4_resumen.csv](exploracion_adam_wd1e-4_resumen.csv), [exploracion_adam_wd1e-4_historial.csv](exploracion_adam_wd1e-4_historial.csv) | Bitácora, sección 18 | Exploración fuera del protocolo: las fases 6 y 7 con Adam wd=1e-4 como base. La generó la bitácora, no el notebook |

## Formato

- **`*_resumen.csv`:** una fila por corrida, con la configuración y las métricas de la **última época**, redondeadas (4 decimales; normas a 2). Las genera `tabla_resumen` / `tabla_resumen_extendida` ([src/reportes.py](../src/reportes.py)).
- **`*_historial.csv`:** formato largo, una fila por corrida y época, sin redondear. Columnas: `nombre`, `epoca`, `perdida_entrenamiento` y `accuracy_entrenamiento` (promedio durante la época, en `train()`), `perdida_entrenamiento_limpio` y `accuracy_entrenamiento_limpio` (train sin aumento, en `eval()`), `perdida_validacion`, `accuracy_validacion`, `norma_parametros` y `norma_gradiente`.
- Para leer los valores sin redondear de forma exacta: `pd.read_csv(ruta, float_precision="round_trip")`.

## Glosario de columnas

| Columna | Significado |
|---|---|
| `train_acc` | Accuracy sobre los ejemplos de train **sin aumento**, en `eval()` (train limpio) |
| `val_acc`, `val_loss` | Accuracy y entropía cruzada sobre los 6k de validación |
| `val_acc_promedio_ultimas_5` | Promedio de val_acc en las últimas 5 épocas (informativo) |
| `brecha` | `train_acc − val_acc` |
| `brecha_perdida` | `val_loss − train_loss` (train limpio) |
| `norma_parametros` | ‖θ‖₂ de todos los pesos y sesgos |
| `norma_gradiente` | Norma L2 del gradiente de la pérdida de datos (sin weight decay), promedio por minibatch en la época |
| `ECE(15 bins)` | Expected Calibration Error sobre validación, 15 bins uniformes `(l, u]` |
| `confianza_menos_accuracy` | Signo de la calibración: positivo = sobreconfianza, negativo = subconfianza (el ECE sin valor absoluto) |
| `actualizaciones` | Pasos del optimizador: ⌈N / lote⌉ × épocas |
| `test_*` | Solo en las 2 corridas evaluadas en test (11.2); vacío en las demás |
