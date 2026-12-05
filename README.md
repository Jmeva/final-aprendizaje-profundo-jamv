# final-aprendizaje-profundo-jamv

Proyecto final de **Aprendizaje Profundo**: *Proyecto de colaboración con IA — dirigir a un agente para hacer deep learning*.
Juan Alejandro Méndez Vargas (A01362165).

## Descripción

Opción 1 del proyecto, **Regularización y generalización**, sobre **Fashion-MNIST**. Parte del grid optimizador × weight decay de la Tarea 5 (MNIST), reproducido como calibración. Encima se estudia:

| Inciso | Experimento | Sección del notebook |
|---|---|---|
| base | Calibración: grid {SGD, SGD+momentum, Adam} × weight decay {0, 1e-4, 1e-3} en MNIST, contra la Tarea 5 | 6 |
| (a) | El mismo grid en Fashion-MNIST: ¿se mantienen las conclusiones? | 7 |
| (b) | Pocos datos: N ∈ {500, 2000, 10000}, con y sin aumento de datos, y accuracy de validación contra N | 8 |
| (c) | Intervención: dropout p = 0.5 sobre la receta de N=2000 | 9 |
| (d) | Calibración: ECE y diagramas de confiabilidad | 10 |
| – | Evaluación única en test y matrices de confusión | 11 |
| – | Cierre: corridas clave e insumos para la recomendación con 2,000 ejemplos | 12 |

**Protocolo:**
- MLP 784→512→10 sin BatchNorm (la red de la Tarea 5).
- Semilla 1234 y el mismo split 54k/6k en todas las corridas.
- Normalización con estadísticas solo de los 54k de train.
- Un factor variado a la vez.
- Métricas de la última época.
- ECE con 15 bins sobre validación.
- El test (10k) se usa una sola vez, al final.

Las correcciones a la especificación están marcadas en el notebook y en el [plan de trabajo](docs/plan_de_trabajo.md).

**Roles:**
- El agente (Claude Code) escribió el código.
- El autor escribió la especificación, verificó el trabajo del agente y escribió las interpretaciones.
- Toda la conversación está en la [transcripción completa](entregables/2_transcripcion_completa.md).

## Esquema del repositorio

```
final-aprendizaje-profundo-jamv/
|-- README.md                       este archivo
|-- pyproject.toml                  dependencias del proyecto (uv)
|-- uv.lock                         versiones exactas del entorno
|-- docs/                           instrucciones, especificación congelada y plan de trabajo
|   |-- ProyectoColaboracionIA.pdf  instrucciones del proyecto
|   |-- Entrega 1 - Tema y especificación_VF.pdf   especificación congelada
|   `-- plan_de_trabajo.md          plan por fases, decisiones de diseño y correcciones marcadas
|-- notebooks/
|   |-- proyecto_final.ipynb        notebook de trabajo: todos los experimentos (secciones 1-12)
|   |-- clase/                      notebooks del curso, usados como referencia para auditar
|   `-- data/                       MNIST y Fashion-MNIST (se descargan solos; fuera de git)
|-- src/                            mecánica: datos, entrenamiento, métricas, reportes y gráficas
|-- resultados/                     CSV de cada experimento (resúmenes e historiales por época)
|-- verificacion/
|   |-- verificacion.ipynb          bitácora de verificación (secciones 1-23)
|   |-- ejecutar_seccion.py         ejecuta una sola sección de la bitácora
|   `-- referencias/                copias "antes del cambio" para comparar
|-- entregables/                    los cinco entregables en su versión final e insumos
|-- tareas/
|   `-- Tarea5_Solucion.ipynb       Tarea 5: punto de partida y referencia de la calibración
`-- transcripcion/                  registro de la sesión con el agente y script que genera el entregable 2
```

| Carpeta o archivo | Qué contiene |
|---|---|
| [docs/](docs/) | [Instrucciones](docs/ProyectoColaboracionIA.pdf), [especificación congelada](docs/Entrega%201%20-%20Tema%20y%20especificación_VF.pdf) y [plan de trabajo](docs/plan_de_trabajo.md) |
| [notebooks/](notebooks/) | [proyecto_final.ipynb](notebooks/proyecto_final.ipynb) y los notebooks de [clase/](notebooks/clase/). Ver su [README](notebooks/README.md) |
| [src/](src/) | Módulos de Python que usa el notebook. Ver su [README](src/README.md) |
| [resultados/](resultados/) | Tablas y curvas en CSV. Ver su [README](resultados/README.md) |
| [verificacion/](verificacion/) | [Bitácora](verificacion/verificacion.ipynb), [ejecutor por secciones](verificacion/ejecutar_seccion.py) y [referencias/](verificacion/referencias/). Ver su [README](verificacion/README.md) |
| [entregables/](entregables/) | Especificación (original y corregida), [transcripción completa](entregables/2_transcripcion_completa.md), [reporte de verificación](entregables/3_reporte_de_verificacion.pdf), [interpretación de resultados](entregables/4_interpretacion_de_resultados.pdf), [reflexión](entregables/5_reflexion.pdf) e insumos. Ver su [README](entregables/README.md) |
| [tareas/](tareas/) | [Tarea5_Solucion.ipynb](tareas/Tarea5_Solucion.ipynb) |
| [transcripcion/](transcripcion/) | Registro de la sesión del agente (`.jsonl`), el script que genera la [transcripción completa](entregables/2_transcripcion_completa.md) (`convertir_transcripcion.py`) y exportaciones parciales (`.txt`). Ver su [README](transcripcion/README.md) |

## Instrucciones

### Requisitos
- [git](https://git-scm.com/) y [uv](https://docs.astral.sh/uv/getting-started/installation/), el gestor de entornos del proyecto. uv instala por su cuenta la versión de Python que haga falta (≥ 3.12).
- Para reproducir **exactamente** los números reportados: una Mac con Apple Silicon (GPU MPS), el dispositivo en el que corrió todo. Con la misma semilla, MPS y CPU dan resultados distintos entre sí, aunque cada uno es reproducible consigo mismo (bitácora, sección 1); otro hardware, como CUDA, tampoco tiene por qué coincidir. En otros equipos el código corre igual (elige CUDA, MPS o CPU solo), pero las cifras pueden variar en los últimos decimales.

### Pasos
1. Clona el repositorio (SSH) y entra a la carpeta:
   ```bash
   git clone git@github.com:Jmeva/final-aprendizaje-profundo-jamv.git
   cd final-aprendizaje-profundo-jamv
   ```
   Con HTTPS: `git clone https://github.com/Jmeva/final-aprendizaje-profundo-jamv.git`.
2. Crea el entorno virtual con las versiones exactas del lockfile:
   ```bash
   uv sync --locked
   ```
3. Abre [notebooks/proyecto_final.ipynb](notebooks/proyecto_final.ipynb) en tu interfaz preferida (VS Code o Jupyter con `uv run jupyter lab`) y selecciona el kernel del `.venv`.
4. Ejecuta el notebook completo (*Run All*).
   - La primera vez descarga MNIST y Fashion-MNIST a `notebooks/data/` (unos 145 MB).
   - En una Mac con MPS la ejecución completa tarda unos 13 minutos.
   - Al terminar, vuelve a escribir los CSV de [resultados/](resultados/).
   - Sin interfaz gráfica:
     ```bash
     cd notebooks && ../.venv/bin/jupyter nbconvert --to notebook --execute --inplace proyecto_final.ipynb
     ```
5. (Opcional) Ejecuta la bitácora de verificación, [verificacion/verificacion.ipynb](verificacion/verificacion.ipynb).
   - Varias secciones leen las salidas guardadas del notebook y los CSV de `resultados/`, así que conviene correrla **después** del paso 4.
   - La ejecución completa tarda más de media hora porque varias secciones reentrenan modelos.
   - Para correr una sola sección:
     ```bash
     .venv/bin/python verificacion/ejecutar_seccion.py "## 23."
     ```

**Sobre el test.** El notebook evalúa el test en una sola celda (11.2), con modelos que se fijaron antes con validación. Volver a ejecutar el notebook repite el mismo cálculo determinista; no es una evaluación nueva. La bitácora (20.5) comprobó que da resultados idénticos.

## Resultados principales

Los mismos números están en [resultados/fase10_corridas_clave.csv](resultados/fase10_corridas_clave.csv). La interpretación y la recomendación están en el notebook (secciones 6–12) y en la [interpretación de resultados](entregables/4_interpretacion_de_resultados.pdf) (entregable 4).

| Modelo | Datos | val_acc | test_acc | ECE (validación / test) |
|---|---|---|---|---|
| Ganadora del grid: SGD+momentum (lr 0.01), wd=1e-3, 30 épocas | 54k | 0.8967 | 0.8910 | 0.0180 / 0.0198 |
| Receta final de N=2000: sin aumento + dropout 0.5, 40 épocas, lote 64 | 2,000 | 0.8457 | 0.8310 | 0.0620 / 0.0730 |
