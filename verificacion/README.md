# verificacion/

Todo el código de **prueba y verificación** del proyecto, separado del notebook de trabajo. Es la evidencia del entregable 3 (reporte de verificación).

| Archivo o carpeta | Qué es |
|---|---|
| [verificacion.ipynb](verificacion.ipynb) | **Bitácora de verificación.** Índice al inicio y 23 secciones, cada una con qué se verifica y por qué, cómo, el código ejecutado y el "Resultado observado" (escrito después de ejecutar) |
| [ejecutar_seccion.py](ejecutar_seccion.py) | Ejecuta una sola sección de la bitácora y guarda sus salidas en ella, sin correr las demás |
| [referencias/](referencias/) | Copias guardadas **antes** de un cambio, para comprobar que el cambio no alteró nada |

## Cómo funciona la bitácora

- No copia el código del proyecto: **ejecuta las celdas del notebook** ([proyecto_final.ipynb](../notebooks/proyecto_final.ipynb)) en un espacio de nombres separado (sección 5.0, `cargar_proyecto`) y prueba esos mismos objetos. Las referencias se recalculan de forma independiente, a partir de los datos crudos.
- Algunas secciones reentrenan corridas para comprobar reproducibilidad; otras leen las salidas guardadas del notebook y los CSV de [resultados/](../resultados/). Por eso conviene ejecutar el notebook del proyecto **antes** que la bitácora.
- El test **no se vuelve a evaluar** en la bitácora: sus secciones (20–23) revisan código y salidas guardadas.

## Ejecutar

- Completa: abrir `verificacion.ipynb` con el kernel del `.venv` y ejecutar todo. Tarda más de media hora.
- Una sección (desde la raíz del repositorio):
  ```bash
  .venv/bin/python verificacion/ejecutar_seccion.py "## 22."
  ```
  Arma un notebook temporal con las celdas de infraestructura (configuración común, 5.0, 6.0 y 8.0) más las de la sección, lo ejecuta desde `verificacion/` y copia las salidas a la bitácora. Desde la fase 7 se usó así, por decisión del autor.

## Secciones

| # | Verificación | Resultado |
|---|---|---|
| 1 | Entorno (`uv.lock`), MPS y reproducibilidad con semilla fija | Reproducible en cada dispositivo; MPS ≠ CPU → todo en MPS |
| 2 | Constantes de normalización de la Tarea 5 contra las de train | La Tarea 5 usa los 60k (incluye validación); el proyecto usa los 54k de train |
| 3 | Dropout de `DeepMLP` (notebook de clase) con una sola capa oculta | Error confirmado: no agrega dropout; el proyecto no reutiliza esa clase |
| 4 | Fase 1: integridad (MD5) y contenido de los datos | OK |
| 5 | Fase 2: split, normalización, subconjuntos de N, aumento y cargadores | OK |
| 6 | Fase 3: modelo, pérdida, eval/no_grad, normas, ECE, matriz de confusión | OK |
| 7 | Reorganización del código en `src/`: equivalencia antes/después | Idéntico bit a bit |
| 8 | Fase 4: protocolo del grid MNIST, referencia de la Tarea 5 y reproducibilidad | OK |
| 9 | Control: ¿las diferencias con la Tarea 5 vienen de la normalización? Medición de train_acc; texto contra salidas de la Tarea 5 | No es la normalización; el código equivale al de la Tarea 5; 16 de 30 cifras del texto de la Tarea 5 no coinciden con sus salidas |
| 10 | ECE: cálculo y patrón no monótono con weight decay | Cálculo correcto; el rebote está dentro del ruido |
| 11 | Adam: val_loss en U mientras val_acc sube | Ver tabla de la sección |
| 12 | Columna del signo de la calibración | Coincide con un cálculo independiente |
| 13 | Fase 5: grid en Fashion-MNIST | OK |
| 14 | Corrección: regla de empate para la ganadora del grid | SGD+momentum wd=1e-3; robusta al umbral |
| 15 | Fase 6: pocos datos | Sin fuga del aumento; receta de N=2000 = sin aumento |
| 16 | Extensión diagnóstica (épocas y rotación del aumento) | Un factor por corrida; fases 4–6 sin cambios |
| 17 | Fase 7: dropout | Solo en train, antes de la última capa; un factor; reproducible |
| 18 | Exploración con Adam wd=1e-4 como base | Se mantiene la regla; conclusiones iguales con ambas bases |
| 19 | Fase 8: calibración y tabla consolidada | Diagramas coherentes con el ECE; sin errores de copia |
| 20 | Fase 9: evaluación única en test | Test solo en 11.2; modelos declarados; reejecuciones idénticas |
| 21 | Fase 10: tablas de cierre | Sin errores de copia; 13 de 13 citas textuales de la especificación |
| 22 | Auditoría final sobre el código final | Todo OK; 33 de 33 comparaciones con factor único |
| 23 | Formato final del notebook y nueva ejecución completa | Ninguna cifra cambió; 19 de 20 CSV idénticos; el otro solo agrega `veredicto` |

## referencias/

| Archivo | Para qué |
|---|---|
| `proyecto_final_antes_de_src.ipynb`, `salidas_bitacora_secciones_5_6_antes_de_src.txt` | Sección 7: el notebook y las salidas de la bitácora antes de mover el código a `src/` |
| `fase*_antes_del_signo.csv` | Sección 12: los CSV de la fase 4 antes de agregar la columna del signo |
| `fase*_antes_de_variantes.csv` | Sección 16: los CSV de las fases 4–6 antes de agregar las variantes de aumento |
| `proyecto_final_antes_de_formato.ipynb` | Sección 23: el notebook antes del formato final (backticks, encabezados, índice, veredictos) |
| `fase9_*_primera_ejecucion.csv` | Sección 20.5: los resultados de la primera evaluación en test, para comprobar que las reejecuciones son idénticas |
