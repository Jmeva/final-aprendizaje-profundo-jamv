"""Datos: descarga, split, normalización, subconjuntos de pocos datos, aumento de datos y cargadores.

Las decisiones (qué índices son train, con qué constantes se normaliza, qué
transformación de aumento se usa) se toman en el notebook; estas funciones
solo las ejecutan.
"""
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision import transforms

TAMANO_LOTE_EVALUACION = 1024


# ----------------------------------------------------------------------------
# Descarga
# ----------------------------------------------------------------------------
def descargar_dataset(clase_dataset, raiz_datos: str) -> dict:
    """Descarga (si no existe) y carga los conjuntos de entrenamiento y prueba de un dataset.

    torchvision guarda los archivos en raiz_datos/<NombreDataset>/raw/ y
    verifica su MD5 al descargarlos. Si ya existen, no los vuelve a descargar.

    Parámetros:
        clase_dataset: clase de torchvision (datasets.MNIST o datasets.FashionMNIST).
        raiz_datos: carpeta raíz donde se guardan los datasets.

    Devuelve:
        dict con "entrenamiento" (60,000 ejemplos) y "prueba" (10,000 ejemplos),
        como objetos de torchvision sin transformar (imágenes uint8 en .data,
        etiquetas en .targets).
    """
    return {
        "entrenamiento": clase_dataset(raiz_datos, train=True, download=True),
        "prueba": clase_dataset(raiz_datos, train=False, download=True),
    }


# ----------------------------------------------------------------------------
# Split y normalización
# ----------------------------------------------------------------------------
def dividir_entrenamiento_validacion(numero_ejemplos: int, fraccion_validacion: float, semilla: int):
    """Divide los índices 0..numero_ejemplos-1 en entrenamiento y validación con una permutación fija.

    Es el mismo procedimiento de la Tarea 5: los primeros
    fraccion_validacion·numero_ejemplos índices de la permutación son
    validación y el resto es entrenamiento. Con la misma semilla, el split es
    idéntico en todas las corridas.

    Devuelve:
        (indices_entrenamiento, indices_validacion): tensores de índices del
        conjunto original. El orden de cada uno es aleatorio y fijo.
    """
    generador = torch.Generator().manual_seed(semilla)
    permutacion = torch.randperm(numero_ejemplos, generator=generador)
    tamano_validacion = int(fraccion_validacion * numero_ejemplos)
    return permutacion[tamano_validacion:], permutacion[:tamano_validacion]


def calcular_constantes_normalizacion(imagenes_uint8: torch.Tensor, indices: torch.Tensor):
    """Media y desviación estándar de los píxeles, en escala [0, 1], de un subconjunto de imágenes.

    Se calcula en doble precisión para evitar errores de redondeo al sumar
    decenas de millones de píxeles.

    Parámetros:
        imagenes_uint8: tensor (N, 28, 28) con los píxeles originales (0-255).
        indices: índices de las imágenes que se usan (en el proyecto, solo las de train).

    Devuelve:
        (media, desviacion_estandar) como números de Python.
    """
    imagenes = imagenes_uint8[indices].double() / 255.0
    return imagenes.mean().item(), imagenes.std().item()


def normalizar_imagenes(imagenes_uint8: torch.Tensor, media: float, desviacion: float) -> torch.Tensor:
    """Convierte imágenes uint8 (N, 28, 28) en tensores float32 normalizados (N, 1, 28, 28).

    Es la versión vectorizada de transforms.Compose([ToTensor(), Normalize((media,), (desviacion,))]):
    divide entre 255, resta la media, divide entre la desviación y agrega el canal.
    """
    return ((imagenes_uint8.float() / 255.0 - media) / desviacion).unsqueeze(1)


def preparar_conjunto_tensores(dataset_torchvision, indices: torch.Tensor, media: float,
                               desviacion: float, dispositivo: torch.device) -> TensorDataset:
    """Arma un TensorDataset pre-normalizado y residente en el dispositivo.

    Parámetros:
        dataset_torchvision: dataset original de torchvision (con .data y .targets).
        indices: índices del conjunto original que se incluyen.
        media, desviacion: constantes de normalización (calculadas solo con train).
        dispositivo: donde quedan los tensores (la GPU, para no copiar en cada lote).
    """
    imagenes = normalizar_imagenes(dataset_torchvision.data[indices], media, desviacion)
    etiquetas = dataset_torchvision.targets[indices]
    return TensorDataset(imagenes.to(dispositivo), etiquetas.to(dispositivo))


# ----------------------------------------------------------------------------
# Subconjuntos de pocos datos
# ----------------------------------------------------------------------------
def construir_subconjuntos_balanceados(etiquetas: torch.Tensor, indices_entrenamiento: torch.Tensor,
                                       tamanos: list, numero_clases: int = 10) -> dict:
    """Construye subconjuntos de train balanceados por clase y anidados.

    Para cada clase se toman los primeros tamano/numero_clases índices de esa
    clase, en el orden (aleatorio y fijo) de indices_entrenamiento. Como ese
    orden es el mismo para todos los tamaños, cada subconjunto contiene al
    anterior por construcción (500 ⊂ 2000 ⊂ 10000). Solo se usan índices de
    train, así que ningún ejemplo de validación puede entrar.

    Parámetros:
        etiquetas: etiquetas del conjunto original completo (60,000).
        indices_entrenamiento: índices de train del split fijo.
        tamanos: lista de tamaños N (cada uno divisible entre numero_clases).
        numero_clases: número de clases.

    Devuelve:
        dict {N: tensor de índices del conjunto original}. Dentro de cada
        subconjunto se conserva el orden aleatorio del split, con las clases
        mezcladas.
    """
    etiquetas_en_orden = etiquetas[indices_entrenamiento]
    subconjuntos = {}
    for tamano in sorted(tamanos):
        assert tamano % numero_clases == 0, f"N={tamano} no es divisible entre {numero_clases}"
        ejemplos_por_clase = tamano // numero_clases
        posiciones_por_clase = []
        for clase in range(numero_clases):
            posiciones_clase = (etiquetas_en_orden == clase).nonzero().flatten()
            assert len(posiciones_clase) >= ejemplos_por_clase, f"clase {clase} sin ejemplos suficientes"
            posiciones_por_clase.append(posiciones_clase[:ejemplos_por_clase])
        posiciones = torch.cat(posiciones_por_clase).sort().values
        subconjuntos[tamano] = indices_entrenamiento[posiciones]
    return subconjuntos


# ----------------------------------------------------------------------------
# Aumento de datos
# ----------------------------------------------------------------------------
class DatasetConAumento(Dataset):
    """Dataset de ENTRENAMIENTO que transforma cada imagen en cada acceso.

    Sigue el mismo camino que un dataset de torchvision con `transform`:
    imagen uint8 → PIL → transformación de aumento → ToTensor → Normalize.
    La transformación se vuelve a muestrear en cada acceso, así que cada época
    ve una versión distinta de cada ejemplo. Su aleatoriedad viene del
    generador global de torch, que fijar_semilla() controla.

    Las imágenes se quedan en CPU; el bucle de entrenamiento mueve cada lote al
    dispositivo. Con transformacion_aumento=None solo normaliza; así se compara
    contra la ruta vectorizada (bitácora de verificación, sección 5.4).

    Parámetros:
        dataset_torchvision: dataset original de torchvision (con .data y .targets).
        indices: índices del conjunto original que se incluyen.
        media, desviacion: constantes de normalización (calculadas solo con train).
        transformacion_aumento: transformación sobre imágenes PIL, o None.
    """

    def __init__(self, dataset_torchvision, indices, media, desviacion, transformacion_aumento):
        self.imagenes_uint8 = dataset_torchvision.data[indices]
        self.etiquetas = dataset_torchvision.targets[indices]
        pasos = [transformacion_aumento] if transformacion_aumento is not None else []
        pasos += [transforms.ToTensor(), transforms.Normalize((media,), (desviacion,))]
        self.transformacion = transforms.Compose(pasos)

    def __len__(self):
        return len(self.etiquetas)

    def __getitem__(self, posicion):
        imagen = Image.fromarray(self.imagenes_uint8[posicion].numpy(), mode="L")
        return self.transformacion(imagen), self.etiquetas[posicion]


# ----------------------------------------------------------------------------
# Cargadores
# ----------------------------------------------------------------------------
def construir_cargador_entrenamiento(dataset, tamano_lote: int, semilla: int) -> DataLoader:
    """DataLoader de entrenamiento: mezcla los ejemplos con un generador propio y fijo.

    Con la misma semilla, todas las configuraciones ven los minibatches en el
    mismo orden; el orden cambia de una época a otra.
    """
    generador = torch.Generator().manual_seed(semilla)
    return DataLoader(dataset, batch_size=tamano_lote, shuffle=True, generator=generador)


def construir_cargador_evaluacion(dataset, tamano_lote: int = TAMANO_LOTE_EVALUACION) -> DataLoader:
    """DataLoader de evaluación (validación, train limpio o test): sin mezclar y sin aumento."""
    return DataLoader(dataset, batch_size=tamano_lote, shuffle=False)
