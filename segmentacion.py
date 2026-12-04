# segmentacion.py
# Métodos para segmentar la lesión a partir de un clic dentro de ella.
# Se importa así:  from segmentacion import (segmentar, segmentar_en_ventana, segmentar_union,
#                                            ventana_alrededor, METODOS)
#
# Regla general: la máscara manual NO se usa acá. Estos métodos solo reciben
# la imagen y el clic. La máscara se usa en paso5_segmentacion.py únicamente
# para simular el clic y para evaluar.
#
# Los 2 métodos trabajan sobre la imagen filtrada con Lee (paso 4), recortada
# en una ventana cuadrada alrededor del clic:
#   a) Region growing -> crece desde el clic (parámetro: tolerancia)
#   b) Random Walker  -> semillas de lesión y de fondo (parámetro: beta)
# y la unión de los dos (segmentar_union), que es el método final.

import numpy as np
import cv2
from scipy import ndimage
from skimage.morphology import disk
from skimage.segmentation import random_walker

METODOS = ["Region growing", "Random Walker"]
NOMBRE_PARAMETRO = {"Region growing": "tolerancia", "Random Walker": "beta"}


def ventana_alrededor(forma, clic, lado):
    """Ventana cuadrada de `lado` px centrada en el clic (recortada si se sale de la imagen)."""
    y, x = clic
    medio = lado // 2
    return (slice(max(y - medio, 0), min(y + medio, forma[0])),
            slice(max(x - medio, 0), min(x + medio, forma[1])))


# ---------------------------------------------------------------------------
# a) Region growing (familia: crecimiento de regiones).
# Arranca con el píxel del clic y agrega los vecinos (8-vecindad: los 8 píxeles
# de alrededor) cuyo gris esté a menos de `tolerancia` del promedio actual de
# la región. El promedio se actualiza y se repite hasta que no entra nadie más.
# Para que sea rápido, en cada vuelta se agregan de una vez todos los vecinos
# del borde que cumplen, y recién después se recalcula el promedio.
# La tolerancia está en niveles de gris (escala 0–255).
# ---------------------------------------------------------------------------
def region_growing(img, clic, tolerancia):
    region = np.zeros(img.shape, dtype=np.uint8)
    region[clic] = 1
    vecindad = np.ones((3, 3), dtype=np.uint8)   # 8-vecindad
    while True:
        promedio = img[region == 1].mean()
        borde = (cv2.dilate(region, vecindad) == 1) & (region == 0)
        nuevos = borde & (np.abs(img - promedio) < tolerancia)
        if not nuevos.any():
            break
        region[nuevos] = 1
    return region == 1


# ---------------------------------------------------------------------------
# b) Random Walker.
# Se marcan semillas: la lesión (un disco de radio 3 px alrededor del clic) y
# el fondo (el marco de 2 px de la ventana). Para cada píxel sin marcar se
# calcula a qué semilla es más probable llegar primero "caminando" al azar
# entre vecinos, y el píxel se asigna a esa. Pasar entre dos vecinos de gris
# muy distinto es difícil, así que el caminante casi no cruza los bordes
# fuertes y el corte entre lesión y fondo cae justo en los bordes.
# beta = cuánto cuesta cruzar un cambio de gris (más alto = los bordes frenan más).
# Necesita beta alto: la semilla de lesión es chica (un disco de radio 3) y la
# de fondo rodea toda la ventana, así que con beta bajo el fondo "invade" la
# lesión (casi todo queda más cerca del marco); al subir beta, los bordes la frenan.
# skimage usa peso = exp(−beta · salto² / (10 · desvío de la ventana)) y no
# pasa la imagen a 0–1: le pasamos la ventana ÷ 255 para que beta tenga la
# escala habitual (con grises de 0 a 255, cualquier salto ya sería un muro).
# La ventana ya viene recortada a la imagen (ventana_alrededor), así que el
# marco de fondo siempre cae sobre píxeles que existen.
# ---------------------------------------------------------------------------
RADIO_SEMILLA = 3
MARCO = 2


def random_walker_desde_clic(img, clic, beta):
    semillas = np.zeros(img.shape, dtype=int)     # 0 = sin etiqueta: decide el algoritmo
    semillas[:MARCO, :] = semillas[-MARCO:, :] = 2  # 2 = fondo (marco de la ventana)
    semillas[:, :MARCO] = semillas[:, -MARCO:] = 2
    y, x = np.ogrid[:img.shape[0], :img.shape[1]]
    semillas[(y - clic[0]) ** 2 + (x - clic[1]) ** 2 <= RADIO_SEMILLA ** 2] = 1   # 1 = lesión (pisa al marco)
    etiquetas = random_walker(img / 255, semillas, beta=beta)
    return etiquetas == 1


# ---------------------------------------------------------------------------
# Refinamiento, igual para todos los métodos:
#   - rellenar agujeros (la lesión es una mancha llena);
#   - apertura con un disco de radio 3 (borra puentes finos y salientes chicas);
#   - quedarse con la mancha que contiene el clic. Si la apertura borró el
#     clic, la segmentación queda vacía.
# ---------------------------------------------------------------------------
def refinar(mascara, clic):
    mascara = ndimage.binary_fill_holes(mascara)
    mascara = ndimage.binary_opening(mascara, structure=disk(3))
    etiquetas, _ = ndimage.label(mascara)
    if etiquetas[clic] == 0:
        return np.zeros(mascara.shape, dtype=bool)
    return etiquetas == etiquetas[clic]


def segmentar(metodo, img, clic, parametro):
    """Segmenta con uno de los 2 métodos. `img` es la ventana de la imagen
    filtrada con Lee y `clic` está en coordenadas de la ventana.
    `parametro` = tolerancia (region growing) o beta (Random Walker).
    Devuelve la máscara ya refinada."""
    if metodo == "Region growing":
        cruda = region_growing(img, clic, parametro)
    elif metodo == "Random Walker":
        cruda = random_walker_desde_clic(img, clic, parametro)
    return refinar(cruda, clic)


def segmentar_en_ventana(metodo, img, clic, lado, parametro):
    """Segmenta con `metodo` dentro de la ventana de `lado` px centrada en el clic.
    `img` y `clic` son de la imagen entera. Devuelve la máscara del tamaño de la
    imagen entera y la ventana usada."""
    ventana = ventana_alrededor(img.shape, clic, lado)
    clic_ventana = (clic[0] - ventana[0].start, clic[1] - ventana[1].start)
    completa = np.zeros(img.shape, dtype=bool)
    completa[ventana] = segmentar(metodo, img[ventana], clic_ventana, parametro)
    return completa, ventana


# ---------------------------------------------------------------------------
# Unión de region growing y Random Walker (el método final).
# Los dos métodos fallan de forma distinta, pero los dos tienden a quedarse
# CORTOS, casi nunca a derramarse:
#   - Random Walker sigue mejor el borde, pero cuando falla se queda en una
#     región chica alrededor del clic (el beta alto lo frena);
#   - region growing casi nunca fracasa, pero se frena un poco antes del borde
#     por la tolerancia.
# La unión (lesión = lo que marque cualquiera de los dos) se queda con "lo más
# lejos que llegó cada uno": si Random Walker falló, la unión es casi igual a
# region growing; si los dos funcionaron, toma el borde de Random Walker.
# No tiene parámetros propios: usa los de cada método elegidos en el paso 5.
# Las dos máscaras contienen el clic, así que la unión es una sola mancha.
# Devuelve la unión y las dos máscaras por separado.
# ---------------------------------------------------------------------------
def segmentar_union(img, clic, lado_rg, tolerancia, lado_rw, beta):
    rg, _ = segmentar_en_ventana("Region growing", img, clic, lado_rg, tolerancia)
    rw, _ = segmentar_en_ventana("Random Walker", img, clic, lado_rw, beta)
    return rg | rw, rg, rw