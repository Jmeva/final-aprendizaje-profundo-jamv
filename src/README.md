# src/

La **mecánica** del proyecto: funciones que el notebook ([proyecto_final.ipynb](../notebooks/proyecto_final.ipynb)) importa. Las **decisiones** del experimento no están aquí: qué índices son train, con qué constantes se normaliza, qué hiperparámetros, qué modelo y en qué orden se ejecuta el protocolo se definen en el notebook. Así, auditar el experimento es leer el notebook, y auditar el código es leer estos módulos.

El notebook agrega la raíz del repositorio a `sys.path` (sección 1) y usa `%autoreload`, así que un cambio en estos archivos se refleja sin reiniciar el kernel.

| Módulo | Qué contiene | Funciones principales |
|---|---|---|
| [reproducibilidad.py](reproducibilidad.py) | Semillas y dispositivo | `fijar_semilla`, `seleccionar_dispositivo` |
| [datos.py](datos.py) | Descarga, split, normalización, subconjuntos de N, aumento de datos y cargadores | `descargar_dataset`, `dividir_entrenamiento_validacion`, `calcular_constantes_normalizacion`, `preparar_conjunto_tensores`, `construir_subconjuntos_balanceados`, `DatasetConAumento`, `construir_cargador_entrenamiento`, `construir_cargador_evaluacion` |
| [entrenamiento.py](entrenamiento.py) | Optimizadores, una época de entrenamiento, predicción, evaluación y bucle completo con mediciones por época | `construir_optimizador`, `entrenar_una_epoca`, `predecir`, `evaluar_en_conjunto`, `entrenar_y_medir` |
| [metricas.py](metricas.py) | Tamaño y normas del modelo, pérdida y accuracy, calibración y matriz de confusión | `contar_parametros`, `norma_parametros`, `norma_gradiente`, `metricas_desde_logits`, `estadisticas_calibracion`, `error_calibracion_esperado`, `confianza_menos_accuracy`, `matriz_confusion` |
| [reportes.py](reportes.py) | Tablas resumen, comparación de configuraciones y regla de selección | `tabla_resumen`, `tabla_resumen_extendida`, `diferencias_entre_configuraciones`, `historial_en_formato_largo`, `seleccionar_con_regla_de_empate`, `actualizaciones_de_entrenamiento` |
| [graficas.py](graficas.py) | Estilo y figuras: ejemplos por clase y aumentados, curvas, accuracy contra N, diagramas de confiabilidad y matriz de confusión | `aplicar_estilo`, `graficar_curvas`, `graficar_accuracy_contra_tamano`, `graficar_diagramas_confiabilidad`, `graficar_matriz_confusion` |

## Dónde están los puntos críticos

| Punto crítico (rúbrica de verificación) | Dónde | Verificado en la bitácora |
|---|---|---|
| Pérdida: `nn.CrossEntropyLoss` sobre logits, sin softmax en el modelo | `entrenar_y_medir` y `entrenar_una_epoca` ([entrenamiento.py](entrenamiento.py)) | 6.3, 22.1 |
| `model.train()` al entrenar; `model.eval()` y `torch.no_grad()` al evaluar | `entrenar_una_epoca` y `predecir` ([entrenamiento.py](entrenamiento.py)) | 6.4, 17.3, 22.1 |
| Normalización solo con train | `calcular_constantes_normalizacion` ([datos.py](datos.py)), llamada con los índices de train en la sección 3.2 del notebook | 2, 5.2, 22.2 |
| Aumento solo en train | `DatasetConAumento` ([datos.py](datos.py)); validación siempre es un `TensorDataset` fijo | 5.5, 15, 22.4 |
| Subconjuntos balanceados, anidados y solo de train | `construir_subconjuntos_balanceados` ([datos.py](datos.py)) | 5.3, 22.3 |
| Mismo orden de lotes entre configuraciones | `construir_cargador_entrenamiento` (generador propio con la semilla) | 5.6, 22.5 |
| Weight decay acoplado (`optim.SGD`/`optim.Adam`, no AdamW) | `construir_optimizador` ([entrenamiento.py](entrenamiento.py)) | Revisión de código (8.2 verifica lr y wd por configuración) |
| ECE con 15 bins `(l, u]` sobre validación, y su signo | `estadisticas_calibracion`, `error_calibracion_esperado`, `confianza_menos_accuracy` ([metricas.py](metricas.py)) | 6.6, 10, 12, 19 |
| Norma del gradiente sin el término de weight decay (antes de `step()`) | `norma_gradiente` ([metricas.py](metricas.py)) | 6.5 |
