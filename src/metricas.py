"""Métricas: tamaño y normas del modelo, pérdida y accuracy, calibración (ECE) y matriz de confusión."""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

NUMERO_BINS_ECE = 15


# ----------------------------------------------------------------------------
# Tamaño y normas del modelo
# ----------------------------------------------------------------------------
def contar_parametros(modelo: nn.Module) -> int:
    """Número de parámetros entrenables del modelo."""
    return sum(parametro.numel() for parametro in modelo.parameters() if parametro.requires_grad)


@torch.no_grad()
def norma_parametros(modelo: nn.Module) -> float:
    """||θ||₂ sobre TODOS los parámetros (pesos y sesgos) concatenados, como en la Tarea 5."""
    suma_cuadrados = sum((parametro.detach() ** 2).sum() for parametro in modelo.parameters())
    return float(torch.sqrt(suma_cuadrados).item())


def norma_gradiente(modelo: nn.Module) -> torch.Tensor:
    """Norma L2 del gradiente actual (.grad) de todos los parámetros, como tensor en el dispositivo.

    Se llama después de backward() y antes de step(): mide el gradiente de la
    pérdida de datos, sin el término de weight decay que el optimizador suma
    dentro de step(). Devuelve un tensor (no un float) para no forzar una
    sincronización con la GPU en cada minibatch.
    """
    normas_por_parametro = [parametro.grad.detach().norm() for parametro in modelo.parameters()
                            if parametro.grad is not None]
    return torch.linalg.vector_norm(torch.stack(normas_por_parametro))


# ----------------------------------------------------------------------------
# Pérdida y accuracy
# ----------------------------------------------------------------------------
def metricas_desde_logits(logits: torch.Tensor, etiquetas: torch.Tensor) -> dict:
    """Pérdida de entropía cruzada media y accuracy a partir de logits.

    La accuracy se calcula como aciertos / total con enteros (exacta), no como
    promedio en float32, que introduce errores de redondeo del orden de 1e-8.
    """
    return {"perdida": F.cross_entropy(logits, etiquetas).item(),
            "accuracy": (logits.argmax(dim=1) == etiquetas).sum().item() / len(etiquetas)}


# ----------------------------------------------------------------------------
# Calibración y matriz de confusión
# ----------------------------------------------------------------------------
def estadisticas_calibracion(logits: torch.Tensor, etiquetas: torch.Tensor,
                             numero_bins: int = NUMERO_BINS_ECE) -> pd.DataFrame:
    """Agrupa las predicciones en bins uniformes de confianza (max softmax).

    Usa el mismo criterio de bins que la Tarea 5: intervalos (inferior, superior],
    y el primero incluye el 0.

    Devuelve:
        DataFrame con una fila por bin: límites, número de ejemplos, fracción del
        total, confianza media y accuracy (NaN si el bin está vacío). Es la base
        del ECE y del diagrama de confiabilidad.
    """
    probabilidades = F.softmax(logits, dim=1)
    confianzas, predicciones = probabilidades.max(dim=1)
    aciertos = (predicciones == etiquetas).float()
    bordes = torch.linspace(0.0, 1.0, numero_bins + 1)
    total_ejemplos = confianzas.numel()

    filas = []
    for indice_bin in range(numero_bins):
        limite_inferior, limite_superior = bordes[indice_bin].item(), bordes[indice_bin + 1].item()
        if indice_bin == 0:
            mascara = (confianzas >= limite_inferior) & (confianzas <= limite_superior)
        else:
            mascara = (confianzas > limite_inferior) & (confianzas <= limite_superior)
        ejemplos_bin = int(mascara.sum().item())
        filas.append({
            "limite_inferior": limite_inferior,
            "limite_superior": limite_superior,
            "ejemplos": ejemplos_bin,
            "fraccion": ejemplos_bin / total_ejemplos,
            "confianza_media": confianzas[mascara].mean().item() if ejemplos_bin else float("nan"),
            "accuracy": aciertos[mascara].mean().item() if ejemplos_bin else float("nan"),
        })
    return pd.DataFrame(filas)


def error_calibracion_esperado(estadisticas: pd.DataFrame) -> float:
    """ECE = Σ_b (|B_b|/N)·|acc(B_b) − conf(B_b)| sobre los bins no vacíos de estadisticas_calibracion()."""
    bins_no_vacios = estadisticas[estadisticas["ejemplos"] > 0]
    return float((bins_no_vacios["fraccion"]
                  * (bins_no_vacios["accuracy"] - bins_no_vacios["confianza_media"]).abs()).sum())


def confianza_menos_accuracy(estadisticas: pd.DataFrame) -> float:
    """Confianza media − accuracy sobre todos los ejemplos: el signo que el ECE no muestra.

    Positivo = sobreconfianza (el modelo confía más de lo que acierta);
    negativo = subconfianza. Equivale a Σ_b (|B_b|/N)·(conf(B_b) − acc(B_b)),
    es decir, el ECE sin el valor absoluto.
    """
    bins_no_vacios = estadisticas[estadisticas["ejemplos"] > 0]
    return float((bins_no_vacios["fraccion"]
                  * (bins_no_vacios["confianza_media"] - bins_no_vacios["accuracy"])).sum())


def matriz_confusion(logits: torch.Tensor, etiquetas: torch.Tensor, numero_clases: int = 10) -> np.ndarray:
    """Matriz de confusión de conteos: filas = clase real, columnas = clase predicha."""
    predicciones = logits.argmax(dim=1)
    conteos = torch.bincount(etiquetas * numero_clases + predicciones, minlength=numero_clases ** 2)
    return conteos.reshape(numero_clases, numero_clases).numpy()
