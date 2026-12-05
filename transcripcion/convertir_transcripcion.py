"""Convierte el registro de una sesión de Claude Code (.jsonl) en una transcripción legible (Markdown).

El .jsonl es el registro completo de la sesión: Claude Code no lo compacta, así que contiene la
conversación desde el primer mensaje, aunque el contexto del agente se haya resumido varias veces.
Este script no edita nada de la conversación; solo cambia el formato:

- Mensajes del usuario y respuestas del agente: completos, en orden cronológico, con fecha y hora (UTC).
- Herramientas: cada comando o edición del agente con su entrada y su salida completas.
- Compactaciones: marcadas donde ocurrieron, con el resumen que recibió el agente.
- Se omiten: la metadata interna de Claude Code (registros de API, snapshots, listas de herramientas),
  los bloques de razonamiento interno del agente (tampoco aparecen en /export) y las imágenes
  (quedan como "[imagen]"). El texto que Claude Code agrega automáticamente a los mensajes
  (recordatorios del sistema, instrucciones de skills) se indica con una línea, sin su contenido,
  salvo con --contexto-completo.
- Datos de la cuenta de Claude Code que vienen en los metadatos (correo e identificadores de cuenta y
  organización) se sustituyen por marcadores.

Con --copia-jsonl se escribe además una copia del .jsonl con esas mismas sustituciones (el resto, idéntico).
La transcripción que se genera a partir de la copia es idéntica a la que se genera a partir del original.

Uso (desde la raíz del repositorio):
    python transcripcion/convertir_transcripcion.py transcripcion/sesion_1_<id>.jsonl
    python transcripcion/convertir_transcripcion.py <archivo.jsonl> -o <salida.md> --contexto-completo
    python transcripcion/convertir_transcripcion.py <archivo.jsonl> --copia-jsonl <copia.jsonl>
"""
import argparse
import collections
import json
import os
import re
from datetime import datetime

MARCADORES_DE_CONTEXTO = ("<system-reminder>", "<browser_instruction>", "<command-name>", "<local-command")
TEXTO_CORREO_OMITIDO = "[correo omitido]"
TEXTO_ID_OMITIDO = "[id de cuenta omitido]"


def leer_registros(ruta_jsonl: str) -> list:
    """Lee el .jsonl: un objeto JSON por línea, en el orden en que Claude Code los escribió."""
    with open(ruta_jsonl, encoding="utf-8") as archivo:
        return [json.loads(linea) for linea in archivo if linea.strip()]


def datos_de_cuenta(registros: list) -> dict:
    """Datos de la cuenta que guarda Claude Code en sus metadatos → marcador que los sustituye.

    - Correo de la cuenta y su nombre de usuario (lo que va antes de la @).
    - Identificadores de la cuenta y de la organización (accountUuid, organizationUuid).
    """
    reemplazos = {}
    for registro in registros:
        for campo in ("accountUuid", "organizationUuid"):
            if registro.get(campo):
                reemplazos[registro[campo]] = TEXTO_ID_OMITIDO
        adjunto = registro.get("attachment") or {}
        if adjunto.get("type") == "credential_org" and adjunto.get("organizationUuid"):
            reemplazos[adjunto["organizationUuid"]] = TEXTO_ID_OMITIDO
        if adjunto.get("type") == "session_context":
            texto = json.dumps(adjunto.get("context", {}), ensure_ascii=False)
            for correo in re.findall(r"[\w.+-]+@[\w-]+\.[\w.]+", texto):
                correo = correo.rstrip(".")
                reemplazos[correo] = TEXTO_CORREO_OMITIDO
                reemplazos[correo.split("@")[0]] = TEXTO_CORREO_OMITIDO
    return reemplazos


def ocultar(texto: str, reemplazos: dict) -> str:
    """Aplica las sustituciones, primero los textos más largos (el correo antes que su nombre de usuario)."""
    for original in sorted(reemplazos, key=len, reverse=True):
        texto = texto.replace(original, reemplazos[original])
    return texto


def fecha_legible(marca_de_tiempo: str) -> str:
    """'2026-12-03T23:51:13.152Z' → '2026-12-03 23:51:13 UTC'."""
    if not marca_de_tiempo:
        return "sin fecha"
    return datetime.fromisoformat(marca_de_tiempo.replace("Z", "+00:00")).strftime("%Y-%m-%d %H:%M:%S UTC")


def bloque_de_codigo(texto: str, lenguaje: str = "") -> str:
    """Bloque de código con una cerca más larga que cualquier secuencia de backticks del texto."""
    mayor_secuencia = max((len(secuencia) for secuencia in re.findall(r"`+", texto)), default=0)
    cerca = "`" * max(3, mayor_secuencia + 1)
    return f"{cerca}{lenguaje}\n{texto.rstrip()}\n{cerca}"


def texto_de_resultado(contenido) -> str:
    """Contenido de un tool_result: texto tal cual; las imágenes, como '[imagen]'."""
    if isinstance(contenido, str):
        return contenido
    partes = []
    for bloque in contenido or []:
        if bloque.get("type") == "text":
            partes.append(bloque["text"])
        elif bloque.get("type") == "image":
            partes.append("[imagen]")
        else:
            partes.append(f"[{bloque.get('type', 'bloque')}]")
    return "\n".join(partes)


def describir_contexto(texto: str) -> str:
    """Línea que indica texto agregado automáticamente por Claude Code, sin su contenido."""
    etiqueta = re.match(r"\s*<([\w-]+)", texto)
    if etiqueta:
        nombre = etiqueta.group(1)
    elif texto.startswith("Base directory for this skill"):
        nombre = "instrucciones de una skill"
    else:
        nombre = "texto"
    return f"> *[Contexto agregado automáticamente por Claude Code: `{nombre}`, {len(texto):,} caracteres]*"


def formatear_herramienta(bloque: dict) -> str:
    """Llamada a una herramienta: nombre, descripción y entrada completa."""
    nombre, entrada = bloque.get("name", "herramienta"), bloque.get("input", {}) or {}
    descripcion = entrada.get("description")
    encabezado = f"**→ {nombre}**" + (f": {descripcion}" if descripcion else "")
    if nombre == "Bash":
        cuerpo = bloque_de_codigo(entrada.get("command", ""), "bash")
        opciones = {clave: valor for clave, valor in entrada.items() if clave not in ("command", "description")}
        if opciones:
            cuerpo += f"\n\n*Opciones:* `{json.dumps(opciones, ensure_ascii=False)}`"
    elif nombre == "Edit":
        cuerpo = (f"Archivo: `{entrada.get('file_path', '')}`"
                  + (" (todas las apariciones)" if entrada.get("replace_all") else "")
                  + "\n\nTexto anterior:\n\n" + bloque_de_codigo(entrada.get("old_string", ""))
                  + "\n\nTexto nuevo:\n\n" + bloque_de_codigo(entrada.get("new_string", "")))
    elif nombre == "Write":
        cuerpo = f"Archivo: `{entrada.get('file_path', '')}`\n\n" + bloque_de_codigo(entrada.get("content", ""))
    else:
        cuerpo = bloque_de_codigo(json.dumps(entrada, ensure_ascii=False, indent=2), "json")
    return f"{encabezado}\n\n{cuerpo}"


def convertir(registros: list, contexto_completo: bool) -> tuple:
    """Devuelve el Markdown de la conversación y un conteo de lo que contiene."""
    secciones, conteo = [], collections.Counter()
    nombres_de_herramienta = {}
    for registro in registros:
        tipo, marca = registro.get("type"), fecha_legible(registro.get("timestamp"))
        if tipo == "system" and registro.get("subtype") == "compact_boundary":
            metadatos = registro.get("compactMetadata", {})
            conteo["compactaciones"] += 1
            secciones.append(f"---\n\n## Compactación de la conversación ({conteo['compactaciones']})\n\n"
                             f"*El contexto del agente se resumió aquí ({metadatos.get('preTokens', '?'):,} → "
                             f"{metadatos.get('postTokens', '?'):,} tokens). Los mensajes anteriores siguen arriba "
                             f"completos; el agente continuó con el resumen que aparece a continuación.*")
            continue
        if tipo not in ("user", "assistant"):
            continue
        contenido = registro["message"]["content"]

        if tipo == "assistant":
            for bloque in contenido:
                if bloque["type"] == "text" and bloque["text"].strip():
                    conteo["respuestas del agente"] += 1
                    secciones.append(f"### Claude · {marca}\n\n{bloque['text'].strip()}")
                elif bloque["type"] == "tool_use":
                    conteo["llamadas a herramientas"] += 1
                    nombres_de_herramienta[bloque["id"]] = bloque.get("name", "")
                    secciones.append(formatear_herramienta(bloque))
                elif bloque["type"] == "thinking":
                    conteo["bloques de razonamiento omitidos"] += 1
            continue

        if registro.get("isCompactSummary"):
            secciones.append(f"### Resumen que recibió el agente · {marca}\n\n" + bloque_de_codigo(contenido, "text"))
            continue
        if isinstance(contenido, str):
            contenido = [{"type": "text", "text": contenido}]
        textos_del_usuario = []
        for bloque in contenido:
            if bloque["type"] == "tool_result":
                conteo["resultados de herramientas"] += 1
                nombre = nombres_de_herramienta.get(bloque.get("tool_use_id"), "herramienta")
                titulo = f"*Resultado de {nombre}" + (" (error)*" if bloque.get("is_error") else "*")
                secciones.append(f"{titulo}\n\n" + bloque_de_codigo(texto_de_resultado(bloque.get("content"))))
            elif bloque["type"] == "text":
                texto = bloque["text"]
                es_contexto = registro.get("isMeta") or texto.lstrip().startswith(MARCADORES_DE_CONTEXTO)
                if texto.lstrip().startswith("<task-notification>"):
                    secciones.append(f"*Aviso de Claude Code (tarea en segundo plano) · {marca}*\n\n"
                                     + bloque_de_codigo(texto))
                elif es_contexto and not contexto_completo:
                    textos_del_usuario.append(describir_contexto(texto))
                elif es_contexto:
                    textos_del_usuario.append(bloque_de_codigo(texto))
                else:
                    textos_del_usuario.append(texto.strip())
            elif bloque["type"] == "image":
                textos_del_usuario.append("[imagen]")
        if any(not linea.startswith("> *[Contexto") for linea in textos_del_usuario):
            conteo["mensajes del usuario"] += 1
            secciones.append(f"## Usuario · {marca}\n\n" + "\n\n".join(textos_del_usuario))
        elif textos_del_usuario:
            secciones.append("\n\n".join(textos_del_usuario))
    return "\n\n".join(secciones), conteo


def main() -> None:
    argumentos = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    argumentos.add_argument("jsonl", help="registro de la sesión (.jsonl)")
    argumentos.add_argument("-o", "--salida", help="archivo Markdown de salida (por defecto, "
                                                   "entregables/2_transcripcion_completa.md)")
    argumentos.add_argument("--contexto-completo", action="store_true",
                            help="incluir completo el texto que Claude Code agrega automáticamente a los mensajes")
    argumentos.add_argument("--copia-jsonl", help="escribir también una copia del .jsonl con las mismas sustituciones")
    parametros = argumentos.parse_args()

    registros = leer_registros(parametros.jsonl)
    reemplazos = datos_de_cuenta(registros)
    # Se sustituye antes de convertir, para que también los conteos de caracteres salgan de los
    # registros ya sustituidos: así el .md es idéntico si se genera desde la copia del .jsonl.
    registros = [json.loads(ocultar(json.dumps(registro, ensure_ascii=False), reemplazos))
                 for registro in registros]
    cuerpo, conteo = convertir(registros, parametros.contexto_completo)

    sesiones = sorted({registro["sessionId"] for registro in registros if registro.get("sessionId")})
    marcas = [registro["timestamp"] for registro in registros
              if registro.get("type") in ("user", "assistant") and registro.get("timestamp")]
    encabezado = "\n".join([
        "# Transcripción completa de la sesión con el agente",
        "",
        f"- **Fuente:** registro .jsonl de Claude Code de la sesión `{', '.join(sesiones)}`.",
        f"- **Generada con:** `transcripcion/convertir_transcripcion.py`.",
        f"- **Desde** {fecha_legible(min(marcas))} **hasta** {fecha_legible(max(marcas))}.",
        "- **Contenido:** " + ", ".join(f"{valor:,} {clave}" for clave, valor in conteo.items()) + ".",
        "- **Formato:** los mensajes del usuario y las respuestas del agente están completos y sin editar. "
        "Cada llamada a una herramienta (→) muestra su entrada y su salida completas. Se omiten la metadata "
        "interna de Claude Code, el razonamiento interno del agente y las imágenes; el texto agregado "
        "automáticamente por Claude Code se indica con una línea.",
        "",
        "---",
    ])
    raiz_del_repositorio = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ruta_salida = parametros.salida or os.path.join(raiz_del_repositorio, "entregables", "2_transcripcion_completa.md")
    with open(ruta_salida, "w", encoding="utf-8") as archivo:
        archivo.write(encabezado + "\n\n" + cuerpo + "\n")
    if parametros.copia_jsonl:
        with open(parametros.jsonl, encoding="utf-8") as original, \
                open(parametros.copia_jsonl, "w", encoding="utf-8") as copia:
            for linea in original:
                copia.write(ocultar(linea, reemplazos))
        print(f"Escrita la copia del .jsonl: {parametros.copia_jsonl}")
    print(f"Escrito {ruta_salida} ({os.path.getsize(ruta_salida) / 1e6:.1f} MB) | " +
          ", ".join(f"{clave}: {valor:,}" for clave, valor in conteo.items()))


if __name__ == "__main__":
    main()
