"""Gráficas: estilo, ejemplos por clase y aumentados, curvas, accuracy contra N, diagramas de confiabilidad y matriz de confusión.

Paleta categórica en orden fijo (validada para daltonismo): el color sigue a la
configuración, nunca a su posición en un ranking. Tintas y cuadrícula recesivas;
nunca dos ejes y en la misma gráfica.
"""
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullFormatter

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


def graficar_ejemplos_aumentados(dataset_con_aumento, posiciones: list, nombres_clases: list, media: float,
                                 desviacion: float, numero_variantes: int = 6, titulo: str = "") -> None:
    """Cuadrícula: cada fila es un ejemplo; la primera columna es la imagen original y las demás,
    versiones aumentadas tal como las recibe la red (des-normalizadas para mostrarlas).

    Usa el mismo DatasetConAumento del entrenamiento, así que muestra exactamente la
    transformación que se aplica. Consume el generador global de torch: fijar la
    semilla antes de llamarla para que la figura sea reproducible.

    Parámetros:
        dataset_con_aumento: DatasetConAumento (src/datos.py).
        posiciones: posiciones dentro de ese dataset que se muestran (una por fila).
        nombres_clases: nombre de cada clase, para rotular las filas.
        media, desviacion: constantes de normalización, para des-normalizar.
        numero_variantes: versiones aumentadas por ejemplo.
    """
    figura, ejes = plt.subplots(len(posiciones), numero_variantes + 1,
                                figsize=(1.3 * (numero_variantes + 1), 1.4 * len(posiciones)), squeeze=False)
    for fila, posicion in enumerate(posiciones):
        etiqueta = int(dataset_con_aumento.etiquetas[posicion])
        ejes[fila, 0].imshow(dataset_con_aumento.imagenes_uint8[posicion].numpy(), cmap="gray", vmin=0, vmax=255)
        ejes[fila, 0].set_ylabel(nombres_clases[etiqueta], fontsize=8, rotation=0, ha="right", va="center")
        for columna in range(1, numero_variantes + 1):
            imagen_aumentada, etiqueta_aumentada = dataset_con_aumento[posicion]
            assert int(etiqueta_aumentada) == etiqueta, "el aumento no debe cambiar la etiqueta"
            ejes[fila, columna].imshow((imagen_aumentada.squeeze(0) * desviacion + media).numpy(),
                                       cmap="gray", vmin=0, vmax=1)
    for columna, eje in enumerate(ejes[0]):
        eje.set_title("original" if columna == 0 else f"aumento {columna}", fontsize=8)
    for eje in ejes.flat:
        eje.set_xticks([])
        eje.set_yticks([])
        eje.grid(False)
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
            if limite_superior / limite_inferior < 10:
                # Menos de una década: se etiquetan también los ticks menores (0.7, 0.8, 0.9, ...).
                eje.yaxis.set_minor_formatter(FORMATO_NUMERO_SIMPLE)
            else:
                # Una década o más: ticks principales en 1, 2 y 5 de cada década (0.05, 0.1, 0.2, 0.5, ...);
                # sin etiquetas en los menores, que se enciman.
                eje.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
                eje.yaxis.set_minor_formatter(NullFormatter())
    ejes[0].legend(loc="best")
    figura.suptitle(titulo, fontsize=13)
    figura.tight_layout()
    plt.show()


def graficar_accuracy_contra_tamano(tabla, titulo: str, referencia: Optional[tuple] = None) -> None:
    """val_acc (sólida) y train limpio (punteada) contra N, sin y con aumento, en escala log de N.

    Parámetros:
        tabla: salida de tabla_resumen con columnas N, aumento, train_acc y val_acc.
        titulo: título de la figura.
        referencia: (etiqueta, valor) opcional, dibujado como línea horizontal gris
            (por ejemplo, la val_acc de la ganadora del grid con los 54k).
    """
    figura, eje = plt.subplots(figsize=(10, 4.5))
    for con_aumento, color in [(False, COLORES_SERIES[0]), (True, COLORES_SERIES[1])]:
        datos = tabla[tabla["aumento"] == con_aumento].sort_values("N")
        etiqueta = "con aumento" if con_aumento else "sin aumento"
        eje.plot(datos["N"], datos["val_acc"], color=color, marker="o", markersize=8, label=f"validación, {etiqueta}")
        eje.plot(datos["N"], datos["train_acc"], color=color, marker="o", markersize=8, linestyle="--", alpha=0.8,
                 label=f"train limpio, {etiqueta}")
    if referencia is not None:
        eje.axhline(referencia[1], color=COLOR_REFERENCIA, linestyle=":", linewidth=1.2, label=referencia[0])
    tamanos = sorted(tabla["N"].unique())
    eje.set(xscale="log", xlabel="N (ejemplos de entrenamiento)", ylabel="accuracy", title=titulo)
    eje.set_xticks(tamanos, [f"{tamano:,}" for tamano in tamanos])
    eje.xaxis.set_minor_formatter(NullFormatter())
    eje.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))      # fuera del área de datos: no tapa líneas
    figura.tight_layout()
    plt.show()


def graficar_diagramas_confiabilidad(resultados: list, titulo: str) -> None:
    """Diagrama de confiabilidad de cada corrida (una columna por corrida).

    Arriba: accuracy por bin de confianza contra la diagonal de calibración
    perfecta; las barras por debajo de la diagonal indican sobreconfianza.
    Abajo: fracción de ejemplos en cada bin (de validación o de test, según las
    estadísticas recibidas), en escala log, en un panel aparte (no se usa un segundo eje y).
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
        metricas = resultado["metricas_finales"]
        titulo_columna = f"{resultado['configuracion'].nombre}\nECE = {metricas['ece']:.4f}"
        if "confianza_menos_accuracy" in metricas:      # signo: + sobreconfianza, − subconfianza
            titulo_columna += f" | conf − acc = {metricas['confianza_menos_accuracy']:+.4f}"
        eje_confiabilidad.set(ylim=(0, 1), ylabel="accuracy", title=titulo_columna)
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
