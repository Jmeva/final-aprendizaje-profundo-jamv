"""Reproducibilidad: semillas y selección del dispositivo."""
import random

import numpy as np
import torch


def fijar_semilla(semilla: int) -> None:
    """Fija las semillas de random, numpy y torch (CPU, MPS y CUDA).

    Se llama ANTES de construir cada modelo y cada DataLoader, para que todas
    las corridas que se comparan arranquen con la misma inicialización y vean
    los minibatches en el mismo orden. Así, la única diferencia entre dos
    corridas es el factor que se está variando (weight decay, N, aumento de
    datos, dropout). También controla el dropout y el aumento de datos.

    Parámetros:
        semilla: valor entero de la semilla.
    """
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)                 # cubre CPU y MPS
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(semilla)


def seleccionar_dispositivo() -> torch.device:
    """Devuelve el mejor dispositivo disponible: CUDA, luego MPS (GPU de Apple), luego CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
