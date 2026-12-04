"""Gráficas: estilo, ejemplos por clase, curvas, diagramas de confiabilidad y matriz de confusión.

Paleta categórica en orden fijo (validada para daltonismo): el color sigue a la
configuración, nunca a su posición en un ranking. Tintas y cuadrícula recesivas;
nunca dos ejes y en la misma gráfica.
"""
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullFormatter

COLORES_SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TINTA_PRIMARIA, TINTA_SECUNDARIA = "#191919", "#666666"
COLOR_CUADRICULA, COLOR_EJE, COLOR_REFERENCIA = "#e7e7e7", "#c2c2c2", "#9c9c9c"
RAMPA_SECUENCIAL_AZUL = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
FORMATO_NUMERO_SIMPLE = FuncFormatter(lambda valor, _: f"{valor:g}")    # 0.3 en vez de 3×10⁻¹

PANELES_CURVAS = [
    # (serie de entrenamiento o None, serie de validación o única, título, etiqueta del eje y, escala)
    ("perdida_entrenamiento_limpio", "perdida_validacion", "Pérdida (- - train limpio, — validación)", "entropía cruzada", "log"),
    ("accuracy_entrenamiento_limpio", "accuracy_validacion", "Accuracy (- - train limpio, — validación)", "accuracy", "linear"),
    (None, "norma_parametros", "Norma de los parámetros", r"$\|\theta\|_2$", "linear"),
    (None, "norma_gradiente", "Norma del gradiente (promedio por época)", r"$\|\nabla_\theta L\|_2$", "log"),
]


def aplicar_estilo() -> None:
    """Aplica el estilo común a todas las figuras del proyecto (se llama una vez, al inicio)."""
    plt.rcParams.update({
        "figure.dpi": 110,
        "axes.edgecolor": COLOR_EJE, "axes.labelcolor": TINTA_SECUNDARIA, "axes.titlecolor": TINTA_PRIMARIA,
        "axes.grid": True, "grid.color": COLOR_CUADRICULA, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": TINTA_SECUNDARIA, "ytick.color": TINTA_SECUNDARIA,
        "lines.linewidth": 2.0, "legend.frameon": False, "legend.fontsize": 8,
        "text.color": TINTA_PRIMARIA,
    })


def graficar_un_ejemplo_por_clase(dataset_torchvision, titulo: str) -> None:
    """Muestra el primer ejemplo de cada clase con su nombre.

    Parámetros:
        dataset_torchvision: dataset de torchvision con .data, .targets y .classes.
        titulo: título de la figura.
    """
    nombres_clases = dataset_torchvision.classes
    figura, ejes = plt.subplots(1, len(nombres_clases), figsize=(1.5 * len(nombres_clases), 2))
    for indice_clase, eje in enumerate(ejes):
        primer_indice = int((dataset_torchvision.targets == indice_clase).nonzero()[0])
        eje.imshow(dataset_torchvision.data[primer_indice].numpy(), cmap="gray")
        eje.set_title(f"{indice_clase}: {nombres_clases[indice_clase]}", fontsize=8)
        eje.axis("off")
    figura.suptitle(titulo, fontsize=11)
    figura.tight_layout()
    plt.show()


def graficar_curvas(resultados: list, titulo: str, colores: Optional[dict] = None) -> None:
    """Curvas por época de varias corridas, en 4 paneles con el mismo eje x.

    Paneles: pérdida y accuracy (train limpio punteado, validación sólida),
    norma de los parámetros y norma del gradiente.

    Parámetros:
        resultados: lista de salidas de ejecutar_experimento (máximo 8).
        titulo: título general de la figura.
        colores: {nombre de la corrida: color}, para que una configuración
            conserve su color entre figuras. Por defecto, COLORES_SERIES en orden.
    """
    assert len(resultados) <= len(COLORES_SERIES), "Más de 8 series: dividir en varias figuras"
    if colores is None:
        colores = {resultado["configuracion"].nombre: COLORES_SERIES[posicion]
                   for posicion, resultado in enumerate(resultados)}
    figura, ejes = plt.subplots(1, len(PANELES_CURVAS), figsize=(18, 4.2))
    for eje, (serie_entrenamiento, serie_principal, titulo_panel, etiqueta_y, escala) in zip(ejes, PANELES_CURVAS):
        for resultado in resultados:
            nombre = resultado["configuracion"].nombre
            historial = resultado["historial"]
            epocas = range(1, len(historial[serie_principal]) + 1)
            if serie_entrenamiento is not None:
                eje.plot(epocas, historial[serie_entrenamiento], color=colores[nombre], linestyle="--", alpha=0.8)
            eje.plot(epocas, historial[serie_principal], color=colores[nombre], label=nombre)
        eje.set(title=titulo_panel, xlabel="época", ylabel=etiqueta_y, yscale=escala)
        eje.title.set_fontsize(10)
        eje.xaxis.set_major_locator(MaxNLocator(integer=True))        # épocas enteras
        if escala == "log":
            eje.yaxis.set_major_formatter(FORMATO_NUMERO_SIMPLE)
            limite_inferior, limite_superior = eje.get_ylim()
            # Etiquetas en los ticks menores solo si el rango cubre menos de una década;
            # con más, se enciman (0.009, 0.008, ...).
            eje.yaxis.set_minor_formatter(FORMATO_NUMERO_SIMPLE if limite_superior / limite_inferior < 10
                                          else NullFormatter())
    ejes[0].legend(loc="best")
    figura.suptitle(titulo, fontsize=13)
    figura.tight_layout()
    plt.show()


def graficar_diagramas_confiabilidad(resultados: list, titulo: str) -> None:
    """Diagrama de confiabilidad de cada corrida (una columna por corrida).

    Arriba: accuracy por bin de confianza contra la diagonal de calibración
    perfecta; las barras por debajo de la diagonal indican sobreconfianza.
    Abajo: fracción de ejemplos de validación en cada bin, en escala log, en un
    panel aparte (no se usa un segundo eje y).
    """
    figura, ejes = plt.subplots(2, len(resultados), figsize=(4.6 * len(resultados), 6.4),
                                sharex=True, gridspec_kw={"height_ratios": [3, 1]}, squeeze=False)
    for columna, resultado in enumerate(resultados):
        estadisticas = resultado["estadisticas_calibracion"]
        centros = (estadisticas["limite_inferior"] + estadisticas["limite_superior"]) / 2
        ancho = (estadisticas["limite_superior"] - estadisticas["limite_inferior"]).iloc[0] * 0.9
        eje_confiabilidad, eje_histograma = ejes[0, columna], ejes[1, columna]

        eje_confiabilidad.plot([0, 1], [0, 1], linestyle="--", color=COLOR_REFERENCIA, linewidth=1.2,
                               label="calibración perfecta")
        eje_confiabilidad.bar(centros, estadisticas["accuracy"], width=ancho, color=COLORES_SERIES[0],
                              label="accuracy del bin")
        eje_confiabilidad.set(ylim=(0, 1), ylabel="accuracy",
                              title=f"{resultado['configuracion'].nombre}\nECE = {resultado['metricas_finales']['ece']:.4f}")
        eje_confiabilidad.title.set_fontsize(10)
        eje_confiabilidad.legend(loc="upper left")

        eje_histograma.bar(centros, estadisticas["fraccion"].where(estadisticas["fraccion"] > 0),
                           width=ancho, color=COLOR_REFERENCIA)
        eje_histograma.set(yscale="log", xlim=(0, 1), xlabel="confianza (max softmax)",
                           ylabel="fracción de\nejemplos")
    figura.suptitle(titulo, fontsize=13)
    figura.tight_layout()
    plt.show()


def graficar_matriz_confusion(matriz: np.ndarray, nombres_clases: list, titulo: str) -> None:
    """Matriz de confusión normalizada por fila (la diagonal es la accuracy de cada clase)."""
    mapa_color = LinearSegmentedColormap.from_list("azul_secuencial", ["#ffffff"] + RAMPA_SECUENCIAL_AZUL)
    matriz_normalizada = matriz / matriz.sum(axis=1, keepdims=True)

    figura, eje = plt.subplots(figsize=(7.5, 6.5))
    imagen = eje.imshow(matriz_normalizada, cmap=mapa_color, vmin=0, vmax=1)
    for fila in range(matriz.shape[0]):
        for columna in range(matriz.shape[1]):
            valor = matriz_normalizada[fila, columna]
            if valor >= 0.005:
                eje.text(columna, fila, f"{valor:.2f}", ha="center", va="center", fontsize=7,
                         color="#ffffff" if valor > 0.5 else TINTA_PRIMARIA)
    eje.set_xticks(range(len(nombres_clases)), nombres_clases, rotation=45, ha="right")
    eje.set_yticks(range(len(nombres_clases)), nombres_clases)
    eje.set(xlabel="clase predicha", ylabel="clase real", title=titulo)
    eje.grid(False)
    figura.colorbar(imagen, ax=eje, fraction=0.046, pad=0.04, label="fracción de la clase real")
    figura.tight_layout()
    plt.show()
