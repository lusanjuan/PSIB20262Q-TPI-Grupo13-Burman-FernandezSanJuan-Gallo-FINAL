# descriptores.py
# Funciones para el paso 6: huella para buscar duplicados, los 5 descriptores
# de la lesión, la textura wavelet (sexto descriptor) y la elipse equivalente
# de una máscara.
# Se importa así:  from descriptores import (huella, mancha_del_clic, descriptores,
#                                           textura_wavelet, energias_wavelet, iou_elipse)
#
# Los descriptores se calculan sobre la imagen limpia SIN filtrar: el paso 4
# mostró que Lee no mejora la textura, y así medimos los grises originales.

import numpy as np
import cv2
import pywt
from scipy import ndimage
from skimage.feature import graycomatrix, graycoprops
from skimage.measure import regionprops
from skimage.draw import ellipse

from filtros import abanico


# ---------------------------------------------------------------------------
# Huella para buscar duplicados.
# Reducimos la imagen a 64x64 y le restamos su versión suavizada (gaussiano
# σ = 4). Lo que queda son los detalles (bordes, estructuras), sin el brillo
# general: dos fotos de la misma lesión tienen huellas parecidas aunque una
# sea más clara que la otra.
# ---------------------------------------------------------------------------
def huella(img):
    chica = cv2.resize(img, (64, 64), interpolation=cv2.INTER_AREA).astype(float)
    return chica - ndimage.gaussian_filter(chica, 4)


# ---------------------------------------------------------------------------
# Si la máscara tiene varias manchas, nos quedamos con la que contiene el clic.
# ---------------------------------------------------------------------------
def mancha_del_clic(mascara, clic):
    etiquetas, _ = ndimage.label(mascara)
    if etiquetas[clic] == 0:
        return np.zeros(mascara.shape, dtype=bool)
    return etiquetas == etiquetas[clic]


# ---------------------------------------------------------------------------
# GLCM (matriz de co-ocurrencia de grises), igual que en el paso 4:
# 32 niveles fijos (nivel = gris // 8), distancia 1, 4 ángulos (0°, 45°, 90°,
# 135°), simétrica. Los píxeles fuera de la región van a un nivel extra (32)
# que después se descarta: así solo cuentan los pares con los dos píxeles
# dentro de la región. Se normaliza para que cada matriz sume 1.
# Homogeneidad = suma de P(i, j) / (1 + (i − j)²): alta cuando los vecinos
# tienen grises parecidos (textura pareja).
# ---------------------------------------------------------------------------
def homogeneidad_glcm(imagen, region):
    niveles = np.clip(np.floor(imagen / 8), 0, 31).astype(np.uint8)
    niveles[~region] = 32
    angulos = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
    P = graycomatrix(niveles, distances=[1], angles=angulos, levels=33, symmetric=True)
    P = P[:32, :32, :, :].astype(float)
    P = P / P.sum(axis=(0, 1), keepdims=True)
    return graycoprops(P, "homogeneity").mean()


# ---------------------------------------------------------------------------
# Anillo de tejido alrededor de la lesión: de 5 a 20 px por fuera del borde,
# dentro del abanico. Los 5 px de margen evitan medir el borde mismo.
# Lo usan la ecogenicidad, la homogeneidad y la textura wavelet.
# ---------------------------------------------------------------------------
def anillo_alrededor(img, lesion):
    distancia = ndimage.distance_transform_edt(~lesion)
    return (distancia >= 5) & (distancia <= 20) & abanico(img)


# ---------------------------------------------------------------------------
# Textura wavelet (la técnica novedosa, usada como descriptor).
# Transformada wavelet estacionaria 2D (pywt.swt2): como la del filtro del
# paso 4, separa la imagen en detalles de distintas escalas, pero SIN
# submuestrear, así cada nivel tiene el mismo tamaño que la imagen y se puede
# medir dentro de la máscara.
#   - Wavelet "sym4", la misma familia que el filtro wavelet del paso 4.
#   - 3 niveles: el 1 ve detalles de ~2 px (el grano del speckle), el 2 de
#     ~4 px y el 3 de ~8 px (estructuras internas: ecos, tabiques, zonas
#     heterogéneas).
#   - En cada nivel, energía de detalle = H² + V² + D² (horizontal, vertical
#     y diagonal) en cada píxel.
# Descriptor = energía de los niveles 2 y 3 dentro de la lesión ÷ la del
# anillo. Mayor que 1 = la lesión es más heterogénea que su entorno a escala
# de 4 a 8 px.
# Por qué niveles 2 y 3: el nivel 1 es casi todo speckle (y la GLCM, con
# vecinos a 1 px, ya mira esa escala). Así la wavelet agrega información a
# una escala que ningún otro descriptor mira.
# Como la imagen está comprimida con un logaritmo (paso 3), un cambio de
# ganancia solo suma una constante, y los detalles no cambian: el descriptor
# no depende de la ganancia. Además es un cociente contra el anillo.
# Para no medir el salto del borde, la lesión se erosiona 3 px (salvo que
# quede muy chica).
# ---------------------------------------------------------------------------
WAVELET_TEXTURA = "sym4"
NIVELES_TEXTURA = 3


def energias_wavelet(img):
    """Devuelve una lista con el mapa de energía de detalle de cada nivel,
    del 1 (fino) al 3 (grueso), del mismo tamaño que img."""
    multiplo = 2 ** NIVELES_TEXTURA      # swt2 pide lados múltiplos de 2^niveles
    alto, ancho = img.shape
    x = np.pad(img.astype(float), ((0, -alto % multiplo), (0, -ancho % multiplo)), mode="reflect")
    coeficientes = pywt.swt2(x, WAVELET_TEXTURA, level=NIVELES_TEXTURA)   # del más grueso al más fino
    energias = [(cH ** 2 + cV ** 2 + cD ** 2)[:alto, :ancho] for _, (cH, cV, cD) in coeficientes]
    return energias[::-1]


def textura_wavelet(img, lesion):
    anillo = anillo_alrededor(img, lesion)
    # Recorte alrededor de lesión + anillo, con 16 px de margen para que el
    # borde del recorte no afecte la transformada
    filas, columnas = np.where(lesion | anillo)
    recorte = (slice(max(filas.min() - 16, 0), filas.max() + 17),
               slice(max(columnas.min() - 16, 0), columnas.max() + 17))
    energias = energias_wavelet(img[recorte])
    gruesa = energias[1] + energias[2]                # niveles 2 y 3

    interior = ndimage.binary_erosion(lesion, iterations=3)
    if interior.sum() < 50:
        interior = lesion
    return gruesa[interior[recorte]].mean() / gruesa[anillo[recorte]].mean()


# ---------------------------------------------------------------------------
# Los 5 descriptores de una lesión (img = imagen limpia sin filtrar,
# lesion = máscara de una sola mancha). Devuelve un diccionario.
#
# 1) Circularidad = 4π·área / perímetro². Vale 1 en un círculo y baja cuanto
#    más irregular es el contorno. Las malignas suelen tener bordes irregulares
#    (espiculados), así que deberían dar menos.
# 2) Alto/ancho = alto ÷ ancho del rectángulo que contiene la lesión. Mayor que
#    1 = la lesión es "más alta que ancha" (crece atravesando los planos del
#    tejido), un signo clásico de malignidad en ecografía.
# 3) Ecogenicidad = media de gris de la lesión ÷ media del anillo de 5 a 20 px
#    por fuera (dentro del abanico, como en el paso 4). Menor que 1 = lesión
#    más oscura que el tejido (hipoecoica).
# 4) Sombra = media de un rectángulo debajo de la lesión (mismo ancho que la
#    lesión, alto = mitad del alto de la lesión) ÷ media de dos rectángulos
#    iguales a los costados, a la misma profundidad. Menor que 1 = el sonido se
#    atenúa al atravesar la lesión (sombra acústica, más común en malignas).
#    Solo cuentan los píxeles dentro del abanico; si alguna de las dos zonas
#    queda vacía (lesión pegada al fondo o al costado), vale NaN.
# 5) Homogeneidad GLCM relativa = homogeneidad de la lesión ÷ la del anillo.
#    Mayor que 1 = la lesión es más pareja por dentro que el tejido de alrededor.
# ---------------------------------------------------------------------------
def descriptores(img, lesion):
    props = regionprops(lesion.astype(np.uint8))[0]
    fila0, columna0, fila1, columna1 = props.bbox       # fila1 y columna1 no incluidas
    alto, ancho = fila1 - fila0, columna1 - columna0

    dentro = abanico(img)
    anillo = anillo_alrededor(img, lesion)

    # Rectángulos para la sombra
    debajo = np.zeros(img.shape, dtype=bool)
    costados = np.zeros(img.shape, dtype=bool)
    filas_sombra = slice(fila1, fila1 + alto // 2)
    debajo[filas_sombra, columna0:columna1] = True
    costados[filas_sombra, max(columna0 - ancho, 0):columna0] = True
    costados[filas_sombra, columna1:columna1 + ancho] = True
    debajo &= dentro
    costados &= dentro
    if debajo.any() and costados.any():
        sombra = img[debajo].mean() / img[costados].mean()
    else:
        sombra = np.nan

    # Recorte alrededor de lesión + anillo, para que la GLCM sea más rápida
    filas, columnas = np.where(lesion | anillo)
    recorte = (slice(filas.min(), filas.max() + 1), slice(columnas.min(), columnas.max() + 1))
    homogeneidad = (homogeneidad_glcm(img[recorte], lesion[recorte])
                    / homogeneidad_glcm(img[recorte], anillo[recorte]))

    return {
        "circularidad": 4 * np.pi * props.area / props.perimeter ** 2,
        "alto/ancho": alto / ancho,
        "ecogenicidad": img[lesion].mean() / img[anillo].mean(),
        "sombra": sombra,
        "homogeneidad": homogeneidad,
    }


# ---------------------------------------------------------------------------
# IoU de una máscara con su elipse equivalente (la elipse con los mismos
# momentos: mismo centro, mismos ejes y misma orientación; regionprops).
# IoU = |A∩B| / |A∪B|. Cerca de 1 = la máscara es casi una elipse (contorno
# liso, dibujado "a mano alzada" redondeado); más bajo = contorno irregular.
# ---------------------------------------------------------------------------
def iou_elipse(lesion):
    props = regionprops(lesion.astype(np.uint8))[0]
    fila_c, columna_c = props.centroid
    elipse = np.zeros(lesion.shape, dtype=bool)
    filas, columnas = ellipse(fila_c, columna_c, props.axis_major_length / 2, props.axis_minor_length / 2,
                              shape=lesion.shape, rotation=props.orientation)
    elipse[filas, columnas] = True
    return (lesion & elipse).sum() / (lesion | elipse).sum()