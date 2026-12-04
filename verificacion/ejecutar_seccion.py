"""Ejecuta UNA sección de la bitácora sin correr la bitácora completa.

La bitácora completa tarda ~25 minutos porque varias secciones reentrenan modelos.
Por decisión del autor (2026-12-04), desde la fase 7 solo se ejecutan las secciones
nuevas; la ejecución completa queda para los checkpoints.

Cómo funciona:
    1. Arma un notebook temporal con las celdas de infraestructura de la bitácora
       (configuración común y herramientas 5.0, 6.0 y 8.0) más las celdas de la sección.
    2. Lo ejecuta con el kernel del .venv desde la carpeta verificacion/.
    3. Copia las salidas de las celdas de la sección a la bitácora (las demás no se tocan).

Uso (desde la raíz del repositorio):
    .venv/bin/python verificacion/ejecutar_seccion.py "## 17."
"""
import os
import sys

import nbformat
from nbclient import NotebookClient

RUTA_BITACORA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "verificacion.ipynb")
MARCADORES_INFRAESTRUCTURA = [
    "# Configuración común de la bitácora",
    "# 5.0 Ejecutar las celdas del proyecto",
    "# 6.0 Cargar las celdas del proyecto",
    "# 8.0 Herramienta",
]


def indices_de_la_seccion(celdas: list, marcador_seccion: str) -> list:
    """Índices de las celdas desde el encabezado de la sección hasta el siguiente encabezado "## "."""
    inicio = next(indice for indice, celda in enumerate(celdas)
                  if celda.cell_type == "markdown" and celda.source.startswith(marcador_seccion))
    fin = next((indice for indice in range(inicio + 1, len(celdas))
                if celdas[indice].cell_type == "markdown" and celdas[indice].source.startswith("## ")), len(celdas))
    return list(range(inicio, fin))


def ejecutar_seccion(marcador_seccion: str, ruta_bitacora: str = RUTA_BITACORA) -> list:
    """Ejecuta la sección y guarda sus salidas en la bitácora. Devuelve los índices de celdas con error."""
    bitacora = nbformat.read(ruta_bitacora, as_version=4)
    indices_infraestructura = [next(indice for indice, celda in enumerate(bitacora.cells)
                                    if celda.cell_type == "code" and marcador in celda.source)
                               for marcador in MARCADORES_INFRAESTRUCTURA]
    indices_seccion = indices_de_la_seccion(bitacora.cells, marcador_seccion)
    indices_codigo_seccion = [indice for indice in indices_seccion if bitacora.cells[indice].cell_type == "code"]

    temporal = nbformat.v4.new_notebook(metadata=bitacora.metadata)
    # En la bitácora completa, estos módulos se importan en secciones anteriores a la infraestructura.
    celda_imports = nbformat.v4.new_code_cell("import json\nimport os\nimport re\nimport sys\n\nimport numpy as np\nimport pandas as pd")
    temporal.cells = [celda_imports] + [nbformat.v4.new_code_cell(bitacora.cells[indice].source)
                                        for indice in indices_infraestructura + indices_codigo_seccion]
    indices_infraestructura = [None] + indices_infraestructura      # la celda de imports cuenta como infraestructura
    NotebookClient(temporal, timeout=3600, kernel_name=bitacora.metadata["kernelspec"]["name"],
                   allow_errors=True,
                   resources={"metadata": {"path": os.path.dirname(ruta_bitacora)}}).execute()

    celdas_ejecutadas = temporal.cells[len(indices_infraestructura):]
    con_error = []
    for indice, celda_ejecutada in zip(indices_codigo_seccion, celdas_ejecutadas):
        bitacora.cells[indice].outputs = celda_ejecutada.outputs
        bitacora.cells[indice].execution_count = None
        if any(salida.get("output_type") == "error" for salida in celda_ejecutada.outputs):
            con_error.append(indice)
    errores_infraestructura = [indice for indice, celda in zip(indices_infraestructura, temporal.cells)
                               if any(salida.get("output_type") == "error" for salida in celda.outputs)]
    nbformat.write(bitacora, ruta_bitacora)
    print(f"Sección '{marcador_seccion}': {len(indices_codigo_seccion)} celdas de código ejecutadas | "
          f"errores en la sección: {con_error} | errores en la infraestructura: {errores_infraestructura}")
    return con_error + errores_infraestructura


if __name__ == "__main__":
    sys.exit(1 if ejecutar_seccion(sys.argv[1]) else 0)
