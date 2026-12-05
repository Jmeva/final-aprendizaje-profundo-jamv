"""Reportes: tabla resumen de corridas y comparación de configuraciones."""
import math
from dataclasses import fields
from typing import Optional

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


def seleccionar_con_regla_de_empate(resultados: list, umbral_empate_pp: float,
                                    epocas_desviacion: range = range(21, 31)) -> tuple:
    """Aplica la regla de selección corregida (corrección a la especificación, fase 5).

    Regla: las corridas cuya val_acc de la última época esté a menos de
    umbral_empate_pp puntos porcentuales de la máxima se consideran empatadas;
    entre ellas gana la de menor val_loss. Se usan los valores sin redondear.

    Parámetros:
        resultados: lista de salidas de ejecutar_experimento.
        umbral_empate_pp: umbral de empate en puntos porcentuales.
        epocas_desviacion: épocas (base 1) sobre las que se informa la desviación
            estándar de val_acc, para documentar el umbral.

    Devuelve:
        (tabla_seleccion, nombre_ganadora, nombre_ganadora_por_ece): la tabla tiene una
        fila por corrida, ordenada por val_acc, con la columna "empatada"; el desempate
        por ECE se reporta como comprobación.
    """
    filas = []
    for resultado in resultados:
        val_acc_epocas = pd.Series(resultado["historial"]["accuracy_validacion"])
        epocas_disponibles = [epoca for epoca in epocas_desviacion if epoca <= len(val_acc_epocas)]
        filas.append({
            "nombre": resultado["configuracion"].nombre,
            "val_acc": resultado["metricas_finales"]["accuracy_validacion"],
            "val_loss": resultado["metricas_finales"]["perdida_validacion"],
            "ECE": resultado["metricas_finales"]["ece"],
            "confianza_menos_accuracy": resultado["metricas_finales"]["confianza_menos_accuracy"],
            f"desviacion val_acc épocas {epocas_desviacion.start}-{epocas_desviacion.stop - 1} (pp)":
                val_acc_epocas.iloc[[epoca - 1 for epoca in epocas_disponibles]].std() * 100,
        })
    tabla_seleccion = pd.DataFrame(filas)
    tabla_seleccion["diferencia con la máxima (pp)"] = (tabla_seleccion["val_acc"].max() - tabla_seleccion["val_acc"]) * 100
    tabla_seleccion["empatada"] = tabla_seleccion["diferencia con la máxima (pp)"] < umbral_empate_pp
    tabla_seleccion = tabla_seleccion.sort_values("val_acc", ascending=False).reset_index(drop=True)

    empatadas = tabla_seleccion[tabla_seleccion["empatada"]]
    nombre_ganadora = empatadas.loc[empatadas["val_loss"].idxmin(), "nombre"]
    nombre_ganadora_por_ece = empatadas.loc[empatadas["ECE"].idxmin(), "nombre"]
    return tabla_seleccion, nombre_ganadora, nombre_ganadora_por_ece


def actualizaciones_de_entrenamiento(configuracion, numero_ejemplos_completo: int) -> int:
    """Pasos del optimizador de una corrida: ⌈N / tamaño de lote⌉ por época × épocas.

    El cargador de entrenamiento no descarta el último lote incompleto, por eso se redondea hacia arriba.
    """
    tamano = configuracion.tamano_entrenamiento or numero_ejemplos_completo
    return math.ceil(tamano / configuracion.tamano_lote) * configuracion.epocas


def tabla_resumen_extendida(resultados: list, numero_ejemplos_completo: int,
                            evaluaciones_test: Optional[dict] = None) -> pd.DataFrame:
    """tabla_resumen() más lo necesario para comparar corridas de distinto régimen de entrenamiento.

    Agrega a cada fila:
        - variante de aumento, épocas, tamaño de lote y número de actualizaciones del optimizador;
        - train_loss (train limpio, en eval(), última época) y brecha_perdida = val_loss − train_loss;
        - test_acc, test_loss, ECE de test y su signo, solo para las corridas evaluadas en test
          (NaN en las demás). No evalúa nada: copia las métricas de evaluaciones_test.

    Parámetros:
        resultados: lista de salidas de ejecutar_experimento.
        numero_ejemplos_completo: tamaño del train completo (columna N y actualizaciones).
        evaluaciones_test: {nombre de la corrida: salida de evaluar_en_conjunto sobre test}.
    """
    evaluaciones_test = evaluaciones_test or {}
    tabla = tabla_resumen(resultados, numero_ejemplos_completo)
    configuraciones = [resultado["configuracion"] for resultado in resultados]
    posicion = tabla.columns.get_loc("dropout") + 1
    tabla.insert(posicion, "variante_aumento",
                 [configuracion.variante_aumento if configuracion.con_aumento else "–" for configuracion in configuraciones])
    tabla.insert(posicion + 1, "épocas", [configuracion.epocas for configuracion in configuraciones])
    tabla.insert(posicion + 2, "lote", [configuracion.tamano_lote for configuracion in configuraciones])
    tabla.insert(posicion + 3, "actualizaciones",
                 [actualizaciones_de_entrenamiento(configuracion, numero_ejemplos_completo)
                  for configuracion in configuraciones])

    perdidas_entrenamiento = [resultado["historial"]["perdida_entrenamiento_limpio"][-1] for resultado in resultados]
    perdidas_validacion = [resultado["metricas_finales"]["perdida_validacion"] for resultado in resultados]
    posicion = tabla.columns.get_loc("val_loss")
    tabla.insert(posicion, "train_loss", [round(perdida, 4) for perdida in perdidas_entrenamiento])
    tabla.insert(posicion + 2, "brecha_perdida",
                 [round(validacion - entrenamiento, 4)
                  for entrenamiento, validacion in zip(perdidas_entrenamiento, perdidas_validacion)])

    columnas_test = {"test_acc": "accuracy", "test_loss": "perdida", "ECE test": "ece",
                     "confianza_menos_accuracy test": "confianza_menos_accuracy"}
    for columna, clave in columnas_test.items():
        tabla[columna] = [round(evaluaciones_test[configuracion.nombre][clave], 4)
                          if configuracion.nombre in evaluaciones_test else float("nan")
                          for configuracion in configuraciones]
    return tabla
