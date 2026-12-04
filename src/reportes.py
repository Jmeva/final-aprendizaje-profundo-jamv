"""Reportes: tabla resumen de corridas y comparación de configuraciones."""
from dataclasses import fields

import pandas as pd

from src.metricas import NUMERO_BINS_ECE


def diferencias_entre_configuraciones(configuracion_a, configuracion_b, campos_ignorados=("nombre",)) -> dict:
    """Campos en los que difieren dos configuraciones (dataclasses del mismo tipo).

    Sirve para comprobar el factor único: entre dos corridas comparables debe
    aparecer un solo campo.

    Devuelve:
        {campo: (valor_a, valor_b)} con los campos distintos, sin los campos ignorados.
    """
    return {campo.name: (getattr(configuracion_a, campo.name), getattr(configuracion_b, campo.name))
            for campo in fields(configuracion_a)
            if campo.name not in campos_ignorados
            and getattr(configuracion_a, campo.name) != getattr(configuracion_b, campo.name)}


def historial_en_formato_largo(resultados: list) -> pd.DataFrame:
    """Historiales por época de varias corridas en una sola tabla (una fila por corrida y época).

    Columnas: nombre, epoca y una columna por serie registrada (pérdidas,
    accuracies, normas). Sirve para guardar las curvas en CSV y rehacer las
    gráficas o el reporte sin volver a entrenar.
    """
    tablas = []
    for resultado in resultados:
        tabla = pd.DataFrame(resultado["historial"])
        tabla.insert(0, "epoca", range(1, len(tabla) + 1))
        tabla.insert(0, "nombre", resultado["configuracion"].nombre)
        tablas.append(tabla)
    return pd.concat(tablas, ignore_index=True)


EPOCAS_PROMEDIO_FINAL = 5


def tabla_resumen(resultados: list, numero_ejemplos_completo: int,
                  numero_bins: int = NUMERO_BINS_ECE) -> pd.DataFrame:
    """Una fila por corrida: configuración y métricas finales (última época; ECE sobre validación).

    Además de val_acc de la última época (el criterio de selección de la
    especificación), incluye val_acc promedio de las últimas
    EPOCAS_PROMEDIO_FINAL épocas: una columna informativa que muestra si la
    elección depende de la época exacta en que se detuvo el entrenamiento.

    Junto al ECE va confianza_menos_accuracy, el signo que el ECE no muestra:
    positivo = sobreconfianza, negativo = subconfianza.

    Parámetros:
        resultados: lista de salidas de ejecutar_experimento (cada una con "configuracion").
        numero_ejemplos_completo: tamaño del train completo, para la columna N
            cuando la configuración no usa un subconjunto.
        numero_bins: número de bins del ECE (solo para el nombre de la columna).
    """
    filas = []
    for resultado in resultados:
        configuracion, metricas = resultado["configuracion"], resultado["metricas_finales"]
        # Si la corrida tiene menos épocas (p. ej. pruebas de humo), se promedian las que hay.
        val_acc_ultimas_epocas = resultado["historial"]["accuracy_validacion"][-EPOCAS_PROMEDIO_FINAL:]
        filas.append({
            "nombre": configuracion.nombre,
            "dataset": configuracion.dataset,
            "optimizador": configuracion.optimizador,
            "lr": configuracion.tasa_aprendizaje,
            "weight_decay": configuracion.weight_decay,
            "N": configuracion.tamano_entrenamiento or numero_ejemplos_completo,
            "aumento": configuracion.con_aumento,
            "dropout": configuracion.probabilidad_dropout,
            "train_acc": round(metricas["accuracy_entrenamiento"], 4),
            "val_acc": round(metricas["accuracy_validacion"], 4),
            f"val_acc_promedio_ultimas_{EPOCAS_PROMEDIO_FINAL}": round(
                sum(val_acc_ultimas_epocas) / len(val_acc_ultimas_epocas), 4),
            "brecha": round(metricas["brecha"], 4),
            "val_loss": round(metricas["perdida_validacion"], 4),
            "norma_parametros": round(metricas["norma_parametros"], 2),
            "norma_gradiente": round(metricas["norma_gradiente"], 4),
            f"ECE({numero_bins} bins)": round(metricas["ece"], 4),
            "confianza_menos_accuracy": round(metricas["confianza_menos_accuracy"], 4),
        })
    return pd.DataFrame(filas)
