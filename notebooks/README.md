# notebooks/

| Archivo o carpeta | Qué es |
|---|---|
| [proyecto_final.ipynb](proyecto_final.ipynb) | **Notebook de trabajo.** Todos los experimentos, con sus salidas guardadas, observaciones e interpretaciones |
| [clase/](clase/) | Notebooks del curso ([Optimizadores](clase/Optimizadores.ipynb) y [Regularizacion](clase/Regularizacion.ipynb)), usados como referencia para auditar el código del agente. No se ejecutan como parte del proyecto |
| `data/` | MNIST y Fashion-MNIST, que descarga la sección 2 del notebook (`data/<Dataset>/raw/`). No va a git (`.gitignore`) |

## proyecto_final.ipynb

El notebook define **qué** se hace: hiperparámetros, modelo, configuraciones y orden del protocolo. El **cómo** (cargadores, bucle de entrenamiento, métricas, tablas y gráficas) vive en [src/](../src/).

| Sección | Contenido | Fase del plan | CSV que guarda |
|---|---|---|---|
| 1 | Dispositivo, semilla y configuración común | 1 | – |
| 2 | Descarga de MNIST y Fashion-MNIST | 1 | – |
| 3 | Split 54k/6k, normalización con train, subconjuntos de N, aumento de datos y cargadores | 2 | – |
| 4 | Modelo: MLP 784→512→10 con dropout opcional | 3 | – |
| 5 | `ConfiguracionExperimento` y ejecutor (semilla → modelo → cargadores → optimizador) | 3 | – |
| 6 | Calibración: grid optimizador × weight decay en MNIST, contra la Tarea 5 | 4 | `fase4_*` |
| 7 | Inciso (a): el grid en Fashion-MNIST; corrección marcada con regla de empate (7.6) | 5 | `fase5_*` |
| 8 | Inciso (b): N ∈ {500, 2000, 10000} con y sin aumento; receta de N=2000 (8.5); extensión diagnóstica (8.7) | 6 | `fase6_*` |
| 9 | Inciso (c): dropout p = 0.5, más la extensión con Adam wd=0 | 7 | `fase7_*` |
| 10 | Inciso (d): ECE, signo de la calibración, diagramas de confiabilidad y tabla consolidada | 8 | `fase8_*` |
| 11 | Evaluación única en test (11.2), matrices de confusión y diagramas en test | 9 | `fase9_*` |
| 12 | Cierre: corridas clave, todas las corridas con N=2000, predicción contra resultado (con veredicto) y recomendación con 2,000 ejemplos | 10 | `fase10_*` |

Cada experimento sigue el mismo formato:
1. la predicción, tomada de la especificación;
2. las celdas de código (corridas, curvas y tablas);
3. **"Observaciones"**: solo hechos y números, escritos después de ejecutar;
4. **"Interpretación"**: la escribe el autor.

**Cómo ejecutarlo:** ver las instrucciones del [README principal](../README.md#instrucciones). En una Mac con MPS tarda unos 13 minutos. Solo la celda 11.2 usa el conjunto de prueba.
