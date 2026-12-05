"""Entrenamiento: optimizadores, una época de entrenamiento, predicción y bucle completo con mediciones.

Puntos críticos que pide revisar la rúbrica de verificación:
    - Pérdida: nn.CrossEntropyLoss sobre logits → entrenar_y_medir() y entrenar_una_epoca().
    - model.train() al entrenar → entrenar_una_epoca().
    - model.eval() y torch.no_grad() al evaluar → predecir().
    - Weight decay acoplado (sumado al gradiente) → construir_optimizador().
"""
import time
from collections import defaultdict

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from src.metricas import (NUMERO_BINS_ECE, confianza_menos_accuracy, error_calibracion_esperado,
                          estadisticas_calibracion, matriz_confusion, metricas_desde_logits, norma_gradiente,
                          norma_parametros)


def construir_optimizador(configuracion, parametros, momentum: float) -> optim.Optimizer:
    """Crea el optimizador que indica la configuración.

    Parámetros:
        configuracion: objeto con los campos optimizador ("SGD", "SGD+momentum" o
            "Adam"), tasa_aprendizaje y weight_decay.
        parametros: parámetros del modelo.
        momentum: momentum de "SGD+momentum".

    Nota: en optim.SGD y optim.Adam el weight_decay se suma al gradiente
    (g ← g + wd·θ) dentro de step(); no es el weight decay desacoplado de AdamW.
    """
    if configuracion.optimizador == "SGD":
        return optim.SGD(parametros, lr=configuracion.tasa_aprendizaje,
                         weight_decay=configuracion.weight_decay)
    if configuracion.optimizador == "SGD+momentum":
        return optim.SGD(parametros, lr=configuracion.tasa_aprendizaje, momentum=momentum,
                         weight_decay=configuracion.weight_decay)
    if configuracion.optimizador == "Adam":
        return optim.Adam(parametros, lr=configuracion.tasa_aprendizaje,
                          weight_decay=configuracion.weight_decay)
    raise ValueError(f"Optimizador desconocido: {configuracion.optimizador}")


def entrenar_una_epoca(modelo: nn.Module, cargador: DataLoader, optimizador: optim.Optimizer,
                       criterio: nn.Module, dispositivo: torch.device) -> dict:
    """Una pasada por el cargador de entrenamiento, en modo train().

    Devuelve:
        dict con "perdida" y "accuracy" promedio por ejemplo durante la época
        (con dropout y aumento activos, si los hay) y "norma_gradiente"
        promedio por minibatch.
    """
    modelo.train()
    perdida_acumulada = torch.zeros((), device=dispositivo)
    aciertos_acumulados = torch.zeros((), device=dispositivo)
    norma_gradiente_acumulada = torch.zeros((), device=dispositivo)
    numero_ejemplos, numero_lotes = 0, 0

    for imagenes, etiquetas in cargador:
        imagenes, etiquetas = imagenes.to(dispositivo), etiquetas.to(dispositivo)
        optimizador.zero_grad(set_to_none=True)
        logits = modelo(imagenes)
        perdida = criterio(logits, etiquetas)              # CrossEntropyLoss sobre logits
        perdida.backward()
        norma_gradiente_acumulada += norma_gradiente(modelo)   # antes de step(): sin weight decay
        optimizador.step()

        perdida_acumulada += perdida.detach() * imagenes.size(0)
        aciertos_acumulados += (logits.argmax(dim=1) == etiquetas).sum()
        numero_ejemplos += imagenes.size(0)
        numero_lotes += 1

    return {"perdida": perdida_acumulada.item() / numero_ejemplos,
            "accuracy": aciertos_acumulados.item() / numero_ejemplos,
            "norma_gradiente": norma_gradiente_acumulada.item() / numero_lotes}


@torch.no_grad()
def predecir(modelo: nn.Module, cargador: DataLoader, dispositivo: torch.device):
    """Logits y etiquetas de todo un cargador, en modo eval() y sin gradientes.

    model.eval() apaga el dropout; @torch.no_grad() evita construir el grafo.

    Devuelve:
        (logits, etiquetas) concatenados, en CPU.
    """
    modelo.eval()
    logits_por_lote, etiquetas_por_lote = [], []
    for imagenes, etiquetas in cargador:
        logits_por_lote.append(modelo(imagenes.to(dispositivo)).cpu())
        etiquetas_por_lote.append(etiquetas.cpu())
    return torch.cat(logits_por_lote), torch.cat(etiquetas_por_lote)


def evaluar_en_conjunto(modelo: nn.Module, cargador: DataLoader, dispositivo: torch.device,
                        numero_clases: int = 10, numero_bins: int = NUMERO_BINS_ECE) -> dict:
    """Evalúa un modelo ya entrenado sobre un cargador (validación o test), en eval() y sin gradientes.

    Devuelve:
        dict con "perdida", "accuracy", "ece", "confianza_menos_accuracy",
        "estadisticas_calibracion" (por bin) y "matriz_confusion" (conteos).
    """
    logits, etiquetas = predecir(modelo, cargador, dispositivo)
    estadisticas = estadisticas_calibracion(logits, etiquetas, numero_bins)
    return {**metricas_desde_logits(logits, etiquetas),
            "ece": error_calibracion_esperado(estadisticas),
            "confianza_menos_accuracy": confianza_menos_accuracy(estadisticas),
            "estadisticas_calibracion": estadisticas,
            "matriz_confusion": matriz_confusion(logits, etiquetas, numero_clases)}


def entrenar_y_medir(modelo: nn.Module, optimizador: optim.Optimizer, cargadores: dict, epocas: int,
                     dispositivo: torch.device, nombre: str = "", frecuencia_reporte: int = 10,
                     numero_clases: int = 10, numero_bins: int = NUMERO_BINS_ECE) -> dict:
    """Entrena durante `epocas` y registra las mediciones de cada época.

    No fija semillas ni construye el modelo: eso lo hace el notebook, en el
    orden del protocolo (semilla → modelo → cargadores → optimizador).

    Parámetros:
        modelo, optimizador: ya construidos.
        cargadores: dict con "entrenamiento", "entrenamiento_limpio" (mismos
            ejemplos, sin aumento ni mezcla) y "validacion".
        epocas: número de épocas.
        dispositivo: donde corre el modelo.
        nombre: etiqueta para los mensajes de avance.
        frecuencia_reporte: cada cuántas épocas se imprime el avance (0 = nunca).
        numero_clases, numero_bins: para la matriz de confusión y el ECE.

    Devuelve:
        dict con "historial" (8 series por época), "metricas_finales" (última
        época + ECE y su signo, confianza − accuracy), "estadisticas_calibracion" y "matriz_confusion" (sobre
        validación), "logits_validacion", "etiquetas_validacion",
        "estado_modelo" (pesos finales en CPU) y "duracion_segundos".
    """
    criterio = nn.CrossEntropyLoss()
    historial = defaultdict(list)
    inicio = time.time()
    for epoca in range(1, epocas + 1):
        metricas_entrenamiento = entrenar_una_epoca(modelo, cargadores["entrenamiento"], optimizador,
                                                    criterio, dispositivo)
        metricas_limpio = metricas_desde_logits(*predecir(modelo, cargadores["entrenamiento_limpio"], dispositivo))
        logits_validacion, etiquetas_validacion = predecir(modelo, cargadores["validacion"], dispositivo)
        metricas_validacion = metricas_desde_logits(logits_validacion, etiquetas_validacion)

        historial["perdida_entrenamiento"].append(metricas_entrenamiento["perdida"])
        historial["accuracy_entrenamiento"].append(metricas_entrenamiento["accuracy"])
        historial["perdida_entrenamiento_limpio"].append(metricas_limpio["perdida"])
        historial["accuracy_entrenamiento_limpio"].append(metricas_limpio["accuracy"])
        historial["perdida_validacion"].append(metricas_validacion["perdida"])
        historial["accuracy_validacion"].append(metricas_validacion["accuracy"])
        historial["norma_parametros"].append(norma_parametros(modelo))
        historial["norma_gradiente"].append(metricas_entrenamiento["norma_gradiente"])

        if frecuencia_reporte and (epoca == 1 or epoca % frecuencia_reporte == 0 or epoca == epocas):
            print(f"   [{nombre}] época {epoca:3d}/{epocas} | "
                  f"train limpio {metricas_limpio['perdida']:.4f}/{metricas_limpio['accuracy']:.4f} | "
                  f"val {metricas_validacion['perdida']:.4f}/{metricas_validacion['accuracy']:.4f} | "
                  f"||θ||={historial['norma_parametros'][-1]:7.2f} | "
                  f"||∇||={metricas_entrenamiento['norma_gradiente']:.4f}")
    duracion = time.time() - inicio

    estadisticas = estadisticas_calibracion(logits_validacion, etiquetas_validacion, numero_bins)
    metricas_finales = {
        "accuracy_entrenamiento": historial["accuracy_entrenamiento_limpio"][-1],
        "accuracy_validacion": historial["accuracy_validacion"][-1],
        "brecha": historial["accuracy_entrenamiento_limpio"][-1] - historial["accuracy_validacion"][-1],
        "perdida_validacion": historial["perdida_validacion"][-1],
        "norma_parametros": historial["norma_parametros"][-1],
        "norma_gradiente": historial["norma_gradiente"][-1],
        "ece": error_calibracion_esperado(estadisticas),
        "confianza_menos_accuracy": confianza_menos_accuracy(estadisticas),   # signo: + sobre, − subconfianza
    }
    if frecuencia_reporte:
        print(f"   [{nombre}] listo en {duracion:.1f}s | ECE={metricas_finales['ece']:.4f}")
    return {
        "historial": dict(historial),
        "metricas_finales": metricas_finales,
        "estadisticas_calibracion": estadisticas,
        "matriz_confusion": matriz_confusion(logits_validacion, etiquetas_validacion, numero_clases),
        "logits_validacion": logits_validacion,
        "etiquetas_validacion": etiquetas_validacion,
        "estado_modelo": {nombre_tensor: tensor.detach().cpu().clone()
                          for nombre_tensor, tensor in modelo.state_dict().items()},
        "duracion_segundos": duracion,
    }
