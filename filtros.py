# filtros.py
# Filtros para suavizar el speckle: Lee (el filtro adaptativo para speckle
# visto en clase) y wavelet (la alternativa con que se lo compara en el paso 4),
# y las funciones
# que necesitan.
# Se importa así:  from filtros import filtro_lee, filtro_wavelet, ruido_para_lee, abanico
#
# Ventana de 7x7: la misma con la que el paso 3 midió la varianza del ruido.
# Lee compara la varianza de cada ventana con la del ruido, así que las dos
# tienen que medirse con la misma ventana.

import os
from functools import lru_cache

import numpy as np
from scipy import ndimage
from skimage.restoration import denoise_wavelet

VENTANA = 7

# Varianza del ruido que usa Lee (en los pasos 4 y 5, que la piden con
# ruido_para_lee). Cambiándola acá, cambia en los dos pasos a la vez.
#   True:  un solo valor, el que midió el paso 3 en parches de tejido homogéneo
#          con ventanas de 7x7. Es una medida del RUIDO: no depende de cuánta
#          estructura tenga cada imagen.
#   False: un valor por imagen, la mediana de su varianza local 7x7
#          (varianza_ruido, más abajo). Esa mediana mezcla ruido y estructura,
#          y como es la mediana, Lee promedia siempre la mitad de cada imagen.
USAR_RUIDO_PASO3 = True
RUTA_RUIDO_PASO3 = "outputs/paso3_speckle/varianza_ruido.txt"


# ---------------------------------------------------------------------------
# Abanico de la sonda y varianza del ruido.
# Abanico = lo que no es fondo negro (gris > 0), con los huecos rellenados
# (dentro del tejido oscuro hay píxeles sueltos en 0 que no son fondo).
# varianza_ruido(img, marcas) = mediana de la varianza local 7x7 de la imagen,
# solo en ventanas enteras dentro del abanico y sin marcas (un valor por imagen).
# ruido_para_lee(img, marcas) = el valor que usa Lee, según USAR_RUIDO_PASO3.
# ---------------------------------------------------------------------------
def abanico(img):
    return ndimage.binary_fill_holes(ndimage.binary_closing(img > 0, np.ones((5, 5))))


def media_y_varianza_local(img):
    x = img.astype(float)
    media = ndimage.uniform_filter(x, VENTANA)
    varianza = ndimage.uniform_filter(x ** 2, VENTANA) - media ** 2
    return media, np.maximum(varianza, 0)


def varianza_ruido(img, mascara_marcas):
    _, varianza = media_y_varianza_local(img)
    valido = abanico(img) & ~mascara_marcas
    valido = ndimage.binary_erosion(valido, np.ones((VENTANA, VENTANA)))
    return np.median(varianza[valido])


@lru_cache(maxsize=1)
def leer_ruido_paso3():
    if not os.path.exists(RUTA_RUIDO_PASO3):
        raise FileNotFoundError(f"No existe {RUTA_RUIDO_PASO3}: corré primero paso3_speckle.py")
    with open(RUTA_RUIDO_PASO3) as archivo:
        return float(archivo.read())


def ruido_para_lee(img, mascara_marcas):
    if USAR_RUIDO_PASO3:
        return leer_ruido_paso3()
    return varianza_ruido(img, mascara_marcas)


# ---------------------------------------------------------------------------
# Filtro de Lee (ventana 7x7).
# Con la media local m y la varianza local v de cada ventana:
#     k = max(0, (v − var_ruido) / v)        salida = m + k · (píxel − m)
# - Si la ventana varía lo mismo que el ruido (v ≈ var_ruido), k ≈ 0 y la
#   salida es la media: suaviza mucho, porque esa variación es solo speckle.
# - Si la ventana varía mucho más que el ruido (un borde), k ≈ 1 y la salida
#   es el píxel original: casi no toca los bordes.
# factor: multiplica la varianza del ruido (1 = la del paso 3; más alto =
# suaviza más). El paso 4 prueba varios.
# peso_lee devuelve el k de cada píxel (lo usan las figuras del paso 4).
# filtro_lee devuelve una imagen float (sin redondear), del mismo tamaño que la entrada.
# ---------------------------------------------------------------------------
def peso_lee(img, var_ruido, factor=1):
    _, v = media_y_varianza_local(img)
    k = np.zeros_like(v)
    hay_variacion = v > 0
    k[hay_variacion] = np.maximum(0, (v[hay_variacion] - factor * var_ruido) / v[hay_variacion])
    return k


def filtro_lee(img, var_ruido, factor=1):
    m, _ = media_y_varianza_local(img)
    k = peso_lee(img, var_ruido, factor)
    return m + k * (img.astype(float) - m)


# ---------------------------------------------------------------------------
# Filtro wavelet (BayesShrink, umbral suave).
# La transformada wavelet descompone la imagen en detalles de distintas
# escalas (finos, medianos, gruesos) más una versión borrosa. Los detalles
# finos, del tamaño del ruido, se achican (o se anulan si son chicos) y los
# grandes, como un borde, casi no se tocan; después se reconstruye la imagen.
# BayesShrink elige cuánto achicar en cada escala según el desvío del ruido.
# - sigma = factor x desvío del ruido, con desvío = raíz de la varianza del
#   paso 3 (en grises de 0 a 255). La imagen se pasa a 0–1 (÷ 255) y el sigma
#   también, y la salida vuelve a 0–255.
# - Wavelet "sym4" y no la Haar (db1) por defecto: la Haar deja artefactos en
#   bloques, sobre todo en los bordes.
# - 3 niveles fijos: con niveles automáticos dependería del tamaño de la imagen,
#   y el paso 4 filtra recortes de tamaños distintos.
# Devuelve una imagen float (sin redondear), del mismo tamaño que la entrada,
# recortada a 0–255 (en los saltos fuertes, como el borde negro del abanico,
# la reconstrucción rebota un poco por debajo de 0 y por encima de 255).
# ---------------------------------------------------------------------------
WAVELET = "sym4"
NIVELES_WAVELET = 3


def filtro_wavelet(img, var_ruido, factor=1):
    sigma = factor * np.sqrt(var_ruido) / 255
    salida = denoise_wavelet(img.astype(float) / 255, sigma=sigma, wavelet=WAVELET,
                             mode="soft", wavelet_levels=NIVELES_WAVELET,
                             method="BayesShrink", channel_axis=None, rescale_sigma=False)
    return np.clip(salida * 255, 0, 255)