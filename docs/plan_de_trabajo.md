# Plan de trabajo: Regularización y generalización en Fashion-MNIST

**Proyecto final de Aprendizaje Profundo**, opción 1. Juan Alejandro Méndez Vargas, A01362165.
Plan acordado con el agente el 2026-12-03, antes de escribir el código de modelo, utilidades y experimentos (ver "Qué voy a pedir" en la especificación congelada).

- Notebook de trabajo: `notebooks/proyecto_final.ipynb`
- Bitácora de verificación: `verificacion/verificacion.ipynb`
- Especificación congelada: `docs/Entrega 1 - Tema y especificación_VF.pdf`

## Forma de trabajo

- **Una fase a la vez.** Al terminar cada fase el agente se detiene y presenta resultados (curvas, tabla y observaciones con números). El trabajo no avanza sin revisión.
- **Cada fase lleva sus verificaciones.** Se registran en la bitácora de verificación como evidencia para el reporte.
- **Predicción → resultado → interpretación.** Cada experimento abre con la predicción tomada textual de la especificación; luego van los resultados y una sección de observaciones con hechos y números. **La interpretación la escribe el autor**; el agente solo la discute cuando se le pide.
- **Protocolo fijo:**
  - Semilla 1234.
  - El mismo split 54k/6k en todas las corridas y un solo factor variado a la vez.
  - Métricas en la última época, como en la Tarea 5.
  - ECE con 15 bins, calculado sobre validación.
  - Todas las corridas en el mismo dispositivo (MPS).
- **Instrumentación por época:**
  - Pérdida y accuracy de train y de validación.
  - Norma de los parámetros $\|\theta\|_2$.
  - Norma del gradiente: la norma L2 del gradiente de la pérdida de datos, calculada después de `backward()` y promediada sobre los minibatches de la época. El weight decay que suman los optimizadores de PyTorch no entra en esta norma.

## Decisiones de diseño

| Tema | Decisión |
|---|---|
| Normalización | Constantes calculadas solo sobre los 54k de train y aplicadas igual a todos los N, a validación, a test y a la réplica en MNIST. La Tarea 5 usa estadísticas de los 60k, que incluyen validación (bitácora, sección 2). |
| Dropout | Después de la ReLU de la capa de 512 y antes de `Linear(512, 10)`. No se reutiliza `DeepMLP` de clase, que con una sola capa oculta no agrega dropout (bitácora, sección 3). |
| Ganadora del grid | Se elige en Fashion-MNIST por val_acc. Aun así se reporta el ECE de todas las configuraciones. **Corrección (2026-12-04, después de ver los resultados de la fase 5):** si la val_acc de la última época está a menos de 0.4 pp de la máxima (≈ desviación de val_acc entre épocas), las configuraciones se consideran empatadas y entre ellas gana la de menor val_loss. Ganadora corregida: SGD+momentum wd=1e-3; por el criterio original ganaba Adam wd=1e-4 (+0.05 pp). Justificación en la sección 7 del notebook; verificación en la bitácora, sección 14. |
| Pocos datos | 40 épocas y batch 64, como el Ejercicio 3 de la Tarea 5. El optimizador, el lr y el WD son los de la ganadora del grid. Así interpretamos "los hiperparámetros de arriba" de la especificación. Limitación: con épocas fijas, el número de actualizaciones crece con N (~320 / 1,280 / 6,280). |
| Subconjuntos de N | Solo de train, balanceados por clase (N/10 ejemplos por clase) y anidados (500 ⊂ 2000 ⊂ 10000); son los mismos para todas las configuraciones. |
| Inciso (d) | Diagramas de confiabilidad de las dos mejores configuraciones del grid de Fashion-MNIST, más el de la receta ganadora de N=2000. |
| Test | Se evalúa una sola vez, al final, con la ganadora del grid. **Corrección (2026-12-04, decidida antes de evaluar en test):** también se evalúa la receta final de N=2000 (sin aumento + dropout 0.5), para sustentar la recomendación. Ambos modelos se fijaron con validación; el test no se usa para elegir entre ellos. La extensión Adam wd=0 + dropout no se evalúa en test. |
| Extensión diagnóstica del aumento (fase 6) | **Agregada el 2026-12-04, después de ver los resultados de la fase 6 (fuera de la especificación).** Como el aumento bajó la val_acc en los tres N, se agregan 4 corridas en N=2000: 80 épocas sin y con aumento, y aumento con rotación de ±5° y sin rotación. No cambian la receta de N=2000 ni la base del dropout; sirven para interpretar y para la recomendación. |
| Extensión | Una corrida extra de Adam con WD=0 y dropout p=0.5, con datos completos, comparada contra Adam con WD=0 del grid. Sirve para contrastar la predicción de "menos sobreconfianza con Adam y WD=0". |

## Fases

| Estado | Fase | Contenido | Inciso | Corridas |
|---|---|---|---|---|
| [x] | 1 | Dispositivo, reproducibilidad y descarga de datos | – | – |
| [x] | 2 | Split, normalización, subconjuntos de N y data loaders | – | – |
| [x] | 3 | Modelo y utilidades (entrenamiento, evaluación, ECE, diagrama de confiabilidad, matriz de confusión) | – | – |
| [x] | 4 | Calibración: grid optimizador × WD en MNIST | base | 9 |
| [x] | 5 | Grid optimizador × WD en Fashion-MNIST → ganadora por val_acc (corregido: regla de empate) | (a) | 9 |
| [x] | 6 | Pocos datos: N ∈ {500, 2000, 10000} × {sin, con aumento} (+ extensión diagnóstica) | (b) | 6 + 4 |
| [x] | 7 | Dropout p=0.5 sobre la ganadora de N=2000, más la extensión de Adam con WD=0 y dropout | (c) | 1 + 1 |
| [x] | 8 | ECE y diagramas de confiabilidad (dos mejores del grid y receta de N=2000) | (d) | – |
| [x] | 9 | Evaluación única en test de la ganadora del grid y de la receta final de N=2000 (corrección), con matrices de confusión y diagramas de confiabilidad | – | – |
| [x] | 10 | Tabla consolidada e insumos para la recomendación con 2,000 ejemplos; entregables 3, 4 y 5 | – | – |

### Fase 1: Dispositivo, reproducibilidad y datos
- Celda de configuración reescrita con la regla de estilo: semilla, función para fijarla y selección del dispositivo.
- Sección de descarga de MNIST y Fashion-MNIST a `notebooks/data/<Dataset>/`. La carpeta está excluida de git.
- *Verificación:* integridad (MD5) de los archivos, formas, rango de píxeles y conteo por clase.

### Fase 2: Split, normalización y loaders
- Split 90/10 con permutación fija, idéntico para MNIST y Fashion-MNIST.
- Constantes de normalización calculadas sobre los 54k; datos pre-normalizados residentes en la GPU.
- Subconjuntos de N balanceados y anidados.
- *Verificación:*
  - Que train, validación y test no se crucen.
  - Que el train normalizado tenga media ≈ 0 y desviación ≈ 1.
  - Que cada subconjunto tenga N/10 ejemplos por clase y esté contenido en el siguiente.
  - Que la ruta con aumento (vía PIL) y la ruta vectorizada coincidan cuando no hay aumento.

### Fase 3: Modelo y utilidades
- MLP 784→512→10 sin BatchNorm, con dropout opcional en la posición corregida.
- Funciones de entrenamiento, evaluación, norma de parámetros, norma del gradiente, ECE, diagrama de confiabilidad y matriz de confusión, más un ejecutor de experimentos común.
- *Verificación:*
  - 407,050 parámetros.
  - `CrossEntropyLoss` sobre logits, sin softmax previo.
  - `eval()` y `no_grad` en la evaluación.
  - La misma inicialización y el mismo orden de lotes entre configuraciones.
  - El ECE contra casos sintéticos y contra una implementación independiente.
  - Las pruebas de dropout de la bitácora.

### Fase 4: Calibración en MNIST
- Grid de la Tarea 5: 30 épocas, batch 128, lr de 1e-2 para SGD y SGD+momentum(0.9) y de 1e-3 para Adam; WD ∈ {0, 1e-4, 1e-3}.
- *Verificación:* contraste con los resultados de la Tarea 5. Las diferencias por el cambio de normalización se documentan.

### Fase 5 (a): Grid en Fashion-MNIST
- Mismo grid que la fase 4. Se elige la ganadora por val_acc. **Corrección:** con regla de empate (0.4 pp) y desempate por val_loss (ver la tabla de decisiones).
- Tabla comparativa MNIST vs. Fashion-MNIST: ¿se mantienen las conclusiones del grid?

### Fase 6 (b): Pocos datos
- Configuración de la ganadora con 40 épocas y batch 64.
- Aumento de datos solo en train: `RandomAffine(degrees=10, translate=(2/28, 2/28), scale=(0.95, 1.05))`. Validación con los mismos 6k sin aumento.
- train_acc medido sobre el train limpio.
- Curva de val_acc contra N (con y sin aumento) y cuadrícula visual que muestra que las transformaciones preservan la etiqueta.
- *Verificación:* que el aumento no llegue al loader de validación.
- **Extensión diagnóstica** (fuera de la especificación): 80 épocas y variantes de rotación en N=2000 (ver la tabla de decisiones).

### Fase 7 (c): Dropout
- La ganadora de N=2000 (con o sin aumento); su único cambio es dropout p=0.5.
- **Extensión:** Adam con WD=0 y dropout p=0.5 sobre los datos completos, contra Adam con WD=0 del grid.
- *Verificación:* comparación campo por campo de las configuraciones; solo debe cambiar el dropout.

### Fase 8 (d): Calibración
- Diagramas de confiabilidad de las dos mejores del grid de Fashion-MNIST y de la receta ganadora de N=2000.
- Tabla con val_acc, $\|\theta\|_2$ y ECE de todas las configuraciones.

### Fase 9: Test
- Una sola celda, al final, evalúa sobre el test la ganadora del grid y la receta final de N=2000 (corrección), y produce sus matrices de confusión.
- *Verificación:* el cargador de test solo aparece en esa celda.

### Fase 10: Cierre
- Tabla consolidada e insumos para la recomendación: qué receta usar con 2,000 ejemplos etiquetados y por qué.
- Después: los entregables 3 (verificación), 4 (interpretación) y 5 (reflexión), y la exportación de la transcripción completa.
