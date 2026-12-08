# paso5_segmentacion.py
# Segmentar la lesión a partir de un clic, con 2 métodos (region growing y
# Random Walker) y con su unión, y compararlos. Los dos trabajan sobre la
# imagen filtrada con Lee (paso 4, factor 1: la varianza del ruido del paso 3).
# Se usan las imágenes con lesión (benignas y malignas) válidas del paso 1,
# limpias de marcas (las guardó el paso 2).
# Se corre desde la carpeta del proyecto:  python3 paso5_segmentacion.py
# Imprime los resultados en la terminal y guarda las figuras en outputs/paso5_segmentacion/.
#
# REGLA GENERAL: la máscara manual se usa SOLO para dos cosas:
#   1) simular el clic del usuario (un punto dentro de la lesión);
#   2) evaluar (comparar la segmentación con la lesión de referencia).
# Nunca se usa para guiar la segmentación ni para recortar: los métodos solo
# ven la imagen y el clic, igual que en un uso real.
#
# Figuras:
#   01_clic_y_ventana.png        clic simulado, lesión de referencia y ventanas, en un ejemplo
#   02_ajuste_parametros.png     Dice medio en ajuste según ventana y parámetro (tolerancia o beta)
#   02b_diagnostico.png          qué error comete cada método (se queda corto o se derrama), con ajuste
#   02c_union.png                la unión: Dice de un método contra el otro y 3 ejemplos
#   03_violines_dice.png         Dice de cada método en evaluación
#   03b_metodos_ejemplo.png      los 2 métodos y la unión sobre una misma imagen
#   04a_dice_por_clase.png       Dice de cada método en benignas y malignas
#   04b_dice_vs_tamanio.png      Dice de cada método según el tamaño de la lesión
#   05_mejores_y_peores.png      las 3 mejores y las 3 peores del método ganador
# Tablas:
#   dice_todos.csv               Dice de cada imagen, método, ventana y parámetro
#   diagnostico_ajuste.csv       lesión afuera y tejido de más de cada método, por imagen de ajuste
#   dice_union.csv               Dice de la unión y de cada método (con sus parámetros elegidos), por imagen
#   tabla_evaluacion.csv         resumen por método en evaluación
#   parametros_elegidos.csv      los parámetros de cada método y cuál es el final (los usa la interfaz)

import os
import shutil
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # no abrir ventanas: solo guardar archivos
import matplotlib.pyplot as plt
from PIL import Image
from joblib import Parallel, delayed
from scipy import ndimage
from scipy.stats import wilcoxon, mannwhitneyu

from comun import armar_tabla, agregar_grupos, cargar_limpia, separar_ajuste_evaluacion
from filtros import filtro_lee, ruido_para_lee
from segmentacion import segmentar, segmentar_union, ventana_alrededor, METODOS, NOMBRE_PARAMETRO

CARPETA_SALIDA = "outputs/paso5_segmentacion"
CARPETA_SEGMENTACIONES = os.path.join(CARPETA_SALIDA, "segmentaciones")
os.makedirs(CARPETA_SEGMENTACIONES, exist_ok=True)

# Dice de todos los métodos y parámetros: si el archivo existe y corresponde a
# las mismas imágenes, se lee en vez de recalcular. Si cambia algo del
# procesamiento (filtro, varianza del ruido, métodos), poner RECALCULAR = True.
RUTA_DICE = os.path.join(CARPETA_SALIDA, "dice_todos.csv")
RECALCULAR = False
# Las segmentaciones se calculan en paralelo, una imagen por núcleo del
# procesador (-1 = todos los núcleos). Se guardan de a tandas: si el script se
# corta, la próxima vez sigue desde donde quedó (archivos *_parcial.csv).
N_NUCLEOS = -1
TANDA = 50

df = agregar_grupos(armar_tabla())
df = df[df["clase"] != "normal"].reset_index(drop=True)   # imágenes con lesión
N = len(df)

VENTANAS = [150, 200, 300]
GRILLA = {   # valores del parámetro de cada método
    "Region growing": [15, 20, 25, 30, 35],   # tolerancia (niveles de gris)
    "Random Walker": [30, 130, 500, 2000, 8000],   # beta (8000 se agregó porque 2000 quedaba en el borde)
}
COLORES_METODO = ["#2a78b5", "#e0a030", "#2e9e4f", "#c8553d", "#8c8c8c"]


def titulo(texto):
    """Imprime un título visible en la terminal."""
    print()
    print("=" * 70)
    print(texto, flush=True)
    print("=" * 70)


def numero(x, decimales=3):
    """Escribe un número con coma decimal (estilo español), sin ceros de más al final."""
    texto = f"{x:.{decimales}f}"
    if "." in texto:
        texto = texto.rstrip("0").rstrip(".")
    return texto.replace(".", ",")


def formato_p(p):
    """Escribe el p-valor sin exponentes: 'p < 0,001' o 'p = 0,042'."""
    if p < 0.001:
        return "p < 0,001"
    return "p = " + numero(p, 3)


def guardar_figura(nombre, dpi=120):
    """Guarda la figura actual en la carpeta de salida, la cierra e imprime la ruta."""
    ruta = os.path.join(CARPETA_SALIDA, nombre)
    plt.savefig(ruta, dpi=dpi)
    plt.close()
    print(f"Figura guardada en {ruta}")


def dice(a, b):
    """Dice = 2·|A∩B| / (|A| + |B|). 1 = coinciden exacto, 0 = no se tocan."""
    total = a.sum() + b.sum()
    if total == 0:
        return 1.0
    return 2 * (a & b).sum() / total


def preparar(fila):
    """Imagen limpia, imagen con Lee y lesión de una fila (Lee con la varianza
    del ruido que indique filtros.py, igual que en el paso 4)."""
    limpia, lesion, mascara_marcas = cargar_limpia(fila, con_marcas=True)
    con_lee = filtro_lee(limpia, ruido_para_lee(limpia, mascara_marcas))
    return limpia, con_lee, lesion


def segmentar_completa(metodo, con_lee, clic, lado, parametro):
    """Segmenta dentro de la ventana centrada en el clic y devuelve la máscara
    del tamaño de la imagen entera, y la ventana usada."""
    ventana = ventana_alrededor(con_lee.shape, clic, lado)
    clic_ventana = (clic[0] - ventana[0].start, clic[1] - ventana[1].start)
    completa = np.zeros(con_lee.shape, dtype=bool)
    completa[ventana] = segmentar(metodo, con_lee[ventana], clic_ventana, parametro)
    return completa, ventana


# ---------------------------------------------------------------------------
# BLOQUE 1. Preparación.
# - Clic simulado: el punto de la máscara más alejado de su borde (el máximo de
#   la transformada de distancia). Es el punto "más adentro" de la lesión,
#   como haría alguien que marca el centro.
# - Lesión de referencia: la mancha de la máscara que contiene el clic (si la
#   imagen tiene varias lesiones, solo se evalúa la que se clickeó).
# - Separación en ajuste (30 %) y evaluación (70 %), estratificada por clase
#   y por grupos de repetidas, semilla 13 (separar_ajuste_evaluacion en
#   comun.py, la misma que usa el paso 4). Los parámetros se eligen SOLO con
#   ajuste y los resultados se reportan SOLO con evaluación.
# - La imagen entera se filtra con Lee (como en el paso 4) y después todos los
#   métodos trabajan dentro de una ventana cuadrada centrada en el clic.
# Figura (01): en una imagen de ejemplo, el clic, la lesión de referencia y
# las tres ventanas que se prueban.
# ---------------------------------------------------------------------------
titulo("BLOQUE 1. Preparación")


def clic_y_referencia(lesion):
    distancia = ndimage.distance_transform_edt(lesion)
    clic = np.unravel_index(np.argmax(distancia), lesion.shape)
    etiquetas, _ = ndimage.label(lesion)
    referencia = etiquetas == etiquetas[clic]
    return clic, referencia


df = separar_ajuste_evaluacion(df)

print(pd.crosstab(df["clase"], df["subconjunto"], margins=True, margins_name="total").to_string())
grupos_en_ambos = df.groupby("grupo")["subconjunto"].nunique().gt(1).sum()
print(f"Grupos de repetidas repartidos entre ajuste y evaluación: {grupos_en_ambos} (tiene que ser 0)")

# 01: clic y ventanas sobre un ejemplo
ID_EJEMPLO = "benign (209)" if "benign (209)" in set(df["id"]) else df["id"].iloc[0]
limpia, con_lee, lesion = preparar(df[df["id"] == ID_EJEMPLO].iloc[0])
clic, referencia = clic_y_referencia(lesion)
fig, eje = plt.subplots(figsize=(9, 7))
eje.imshow(con_lee, cmap="gray", vmin=0, vmax=255)
eje.contour(referencia, levels=[0.5], colors="lime", linewidths=1.5)
for lado, color in zip(VENTANAS, ["#ffd23f", "#ff8c42", "#ff3c38"]):
    v = ventana_alrededor(con_lee.shape, clic, lado)
    eje.add_patch(plt.Rectangle((v[1].start, v[0].start), v[1].stop - v[1].start, v[0].stop - v[0].start,
                                fill=False, edgecolor=color, linewidth=2, label=f"ventana {lado} px"))
eje.plot(clic[1], clic[0], "+", color="cyan", markersize=18, markeredgewidth=3, label="clic simulado")
eje.legend(loc="lower right")
eje.set_title(f"{ID_EJEMPLO} con Lee: clic (punto más interior), referencia (verde) y ventanas")
eje.axis("off")
plt.tight_layout()
guardar_figura("01_clic_y_ventana.png", dpi=100)


# ---------------------------------------------------------------------------
# Cálculo del Dice de todos los métodos, ventanas y parámetros, en todas las
# imágenes con lesión. Calcular todo de una vez es más rápido (cada imagen se
# filtra una sola vez); después, la elección de parámetros usa SOLO las filas
# de ajuste y la evaluación SOLO las filas de evaluación.
# Los métodos están explicados en segmentacion.py, los dos sobre la imagen con Lee:
#   a) region growing (parámetro: tolerancia);
#   b) Random Walker (parámetro: beta).
# Los dos terminan con el mismo refinamiento: rellenar agujeros, apertura con
# disco de radio 3 y quedarse con la mancha que contiene el clic.
# Se guarda también el área de la lesión de referencia (para la figura 04b) y
# el desvío de la ventana en escala 0–1 (para interpretar el beta elegido).
# ---------------------------------------------------------------------------
titulo(f"Calculando las segmentaciones ({N} imágenes; tarda unos minutos)")

resultados = None
if os.path.exists(RUTA_DICE) and not RECALCULAR:
    guardados = pd.read_csv(RUTA_DICE)
    if set(guardados["id"]) == set(df["id"]) and {"area", "parametro"} <= set(guardados.columns):
        resultados = guardados.drop(columns="subconjunto", errors="ignore")
        print(f"Resultados leídos de {RUTA_DICE} (no se recalculan las segmentaciones)")
    else:
        print(f"{RUTA_DICE} es de otras imágenes o de una versión anterior: se recalcula")

def en_paralelo(funcion, imagenes, ruta_parcial):
    """Aplica funcion(fila) -> lista de filas de resultados a cada imagen, en
    paralelo (N_NUCLEOS procesos) y de a tandas de TANDA imágenes. Después de
    cada tanda guarda lo hecho en ruta_parcial; si el script se corta, la
    próxima vez retoma desde ahí. Al terminar borra ruta_parcial."""
    filas = []
    if os.path.exists(ruta_parcial):
        filas = pd.read_csv(ruta_parcial).to_dict("records")
        print(f"  Retomando: {len({f['id'] for f in filas})} imágenes ya calculadas en {ruta_parcial}")
    hechas = {f["id"] for f in filas}
    pendientes = imagenes[~imagenes["id"].isin(hechas)]
    for inicio in range(0, len(pendientes), TANDA):
        tanda = pendientes.iloc[inicio:inicio + TANDA]
        for resultado in Parallel(n_jobs=N_NUCLEOS)(delayed(funcion)(fila) for _, fila in tanda.iterrows()):
            filas.extend(resultado)
        pd.DataFrame(filas).to_csv(ruta_parcial, index=False)
        print(f"  {len(hechas) + inicio + len(tanda)} de {len(imagenes)}", flush=True)
    if os.path.exists(ruta_parcial):
        os.remove(ruta_parcial)
    return pd.DataFrame(filas)


def calcular(combinaciones, imagenes, nombre="grilla"):
    """Dice de cada imagen para cada (método, ventana, parámetro) de la lista.
    Guarda también si skimage avisó "probability range outside [0, 1]" y qué
    fracción de la ventana ocupa la segmentación (0 = vacía, 1 = toda).
    En paralelo (ver en_paralelo)."""
    return en_paralelo(lambda fila: calcular_una(fila, combinaciones), imagenes,
                       os.path.join(CARPETA_SALIDA, f"{nombre}_parcial.csv"))


def calcular_una(fila, combinaciones):
    """Las filas de resultados de una imagen (una por combinación)."""
    filas = []
    limpia, con_lee, lesion = preparar(fila)
    clic, referencia = clic_y_referencia(lesion)   # la máscara solo se usa acá...
    for metodo, lado, parametro in combinaciones:
        with warnings.catch_warnings(record=True) as avisos:
            warnings.simplefilter("always")
            completa, ventana = segmentar_completa(metodo, con_lee, clic, lado, parametro)
        filas.append({
            "id": fila["id"], "clase": fila["clase"],
            "metodo": metodo, "ventana": lado, "parametro": parametro,
            "dice": dice(completa, referencia),          # ...y acá, para evaluar
            "area": int(referencia.sum()), "desvio": con_lee[ventana].std() / 255,
            "aviso": any("probability range" in str(a.message) for a in avisos),
            "fraccion_ventana": completa[ventana].mean(),
        })
    return filas


if resultados is None:
    resultados = calcular([(metodo, lado, p) for lado in VENTANAS for metodo in METODOS for p in GRILLA[metodo]], df)
    resultados.to_csv(RUTA_DICE, index=False)
    print(f"Resultados guardados en {RUTA_DICE}")

# El subconjunto se toma siempre de la separación de arriba (no del archivo)
resultados = resultados.merge(df[["id", "subconjunto"]], on="id")


# ---------------------------------------------------------------------------
# BLOQUE 2. Ajuste de parámetros (SOLO con el subconjunto de ajuste).
# Para los dos métodos probamos ventanas de 150, 200 y 300 px; en region
# growing, tolerancias de 15 a 35 niveles de gris; en Random Walker, beta 30,
# 130, 500, 2000 y 8000. Como en Random Walker el mejor quedaba en el borde
# (beta 8000 y ventana 300), su grilla se extiende SOLO con las imágenes de
# ajuste: beta 32000 y 128000 (y 512000 si el mejor sigue en el borde) con
# ventanas 200, 300 y 400, y la ventana 400 con los beta de antes. Esas
# combinaciones se guardan aparte (dice_rw_extension.csv) y, de evaluación,
# solo se calcula la combinación elegida.
# También se cuenta en cuántas segmentaciones skimage avisa "probability range
# outside [0, 1]" (pasa con beta muy alto) y si quedan vacías o llenan la ventana.
# Regla de elección: entre las combinaciones cuyo Dice medio en ajuste queda a
# menos de 0,01 del mejor (empatadas en la práctica), elegimos la que tiene
# MENOS fracasos (% de imágenes con Dice < 0,4). Un fracaso suele ser una fuga:
# la región se derrama al tejido de alrededor. Así, entre dos combinaciones que
# en promedio andan igual, se prefiere la más robusta (por ejemplo, una ventana
# más chica, que frena las fugas).
# Para el beta elegido se imprime cuánto pesa cruzar un borde típico (salto de
# 60 grises) comparado con un salto típico del speckle (9 grises, el desvío
# del ruido del paso 3), con el desvío mediano de las ventanas de ajuste.
# Figura (02): Dice medio en ajuste según la ventana, un panel por método y
# una línea por valor del parámetro. El punto elegido va marcado.
# ---------------------------------------------------------------------------
titulo("BLOQUE 2. Ajuste de parámetros (subconjunto de ajuste)")

EMPATE = 0.01          # diferencias de Dice medio menores a esto se consideran empate
UMBRAL_FRACASO = 0.4   # Dice < 0,4 = fracaso (casi siempre, una fuga)

def elegir(resultados):
    """Dice medio y % de fracasos en ajuste por combinación, y la elegida de cada método."""
    ajuste = resultados[resultados["subconjunto"] == "ajuste"]
    promedios = (ajuste.groupby(["metodo", "ventana", "parametro"])["dice"]
                 .agg(dice="mean", fracasos=lambda v: 100 * (v < UMBRAL_FRACASO).mean())
                 .reset_index())
    filas_elegidas = []
    for metodo in METODOS:
        del_metodo = promedios[promedios["metodo"] == metodo]
        candidatos = del_metodo[del_metodo["dice"] >= del_metodo["dice"].max() - EMPATE]
        filas_elegidas.append(candidatos.sort_values(["fracasos", "dice"], ascending=[True, False]).iloc[0])
    return ajuste, promedios, pd.DataFrame(filas_elegidas).set_index("metodo")


ajuste, promedios, elegidos = elegir(resultados)

# Extensión de la grilla de Random Walker (SOLO ajuste)
RUTA_EXTENSION = os.path.join(CARPETA_SALIDA, "dice_rw_extension.csv")
VENTANAS_EXTENSION = [200, 300, 400]
BETAS_EXTENSION = [32000, 128000]
BETA_SIGUIENTE = 512000    # se prueba solo si el mejor sigue en 128000
imagenes_ajuste = df[df["subconjunto"] == "ajuste"]
imagenes_evaluacion = df[df["subconjunto"] == "evaluación"]

if os.path.exists(RUTA_EXTENSION) and not RECALCULAR:
    extension = pd.read_csv(RUTA_EXTENSION)
    print(f"Extensión de Random Walker leída de {RUTA_EXTENSION}")
else:
    print(f"Extensión de la grilla de Random Walker ({len(imagenes_ajuste)} imágenes de ajuste)...")
    combinaciones = ([("Random Walker", 400, b) for b in GRILLA["Random Walker"]] +
                     [("Random Walker", v, b) for v in VENTANAS_EXTENSION for b in BETAS_EXTENSION])
    extension = calcular(combinaciones, imagenes_ajuste, "extension")
    extension.to_csv(RUTA_EXTENSION, index=False)


def con_extension():
    return pd.concat([resultados, extension.merge(df[["id", "subconjunto"]], on="id")], ignore_index=True)


todos = con_extension()
ajuste, promedios, elegidos = elegir(todos)
beta_maximo = todos.loc[todos["metodo"] == "Random Walker", "parametro"].max()
if elegidos.loc["Random Walker", "parametro"] == beta_maximo and beta_maximo < BETA_SIGUIENTE:
    print(f"El mejor beta sigue en el borde ({numero(beta_maximo)}): se agrega beta = {BETA_SIGUIENTE}")
    nuevas = calcular([("Random Walker", v, BETA_SIGUIENTE) for v in VENTANAS_EXTENSION], imagenes_ajuste, "beta_siguiente")
    extension = pd.concat([extension, nuevas], ignore_index=True)
    extension.to_csv(RUTA_EXTENSION, index=False)
    todos = con_extension()
    ajuste, promedios, elegidos = elegir(todos)
e = elegidos.loc["Random Walker"]
sigue_subiendo = e["parametro"] == todos.loc[todos["metodo"] == "Random Walker", "parametro"].max()
if sigue_subiendo:
    print(f"ATENCIÓN: el beta elegido ({numero(e['parametro'])}) sigue en el borde de la grilla.")
if e["ventana"] == todos.loc[todos["metodo"] == "Random Walker", "ventana"].max():
    print(f"ATENCIÓN: la ventana elegida ({int(e['ventana'])} px) es la más grande de la grilla.")

# La combinación elegida de Random Walker, en las imágenes de evaluación (si falta)
elegida_rw = ((todos["metodo"] == "Random Walker") & (todos["ventana"] == e["ventana"])
              & (todos["parametro"] == e["parametro"]) & (todos["subconjunto"] == "evaluación"))
if not elegida_rw.any() and not sigue_subiendo:
    print(f"Calculando Random Walker (ventana {int(e['ventana'])}, beta {numero(e['parametro'])}) "
          f"en las {len(imagenes_evaluacion)} imágenes de evaluación...")
    nuevas = calcular([("Random Walker", int(e["ventana"]), e["parametro"])], imagenes_evaluacion, "rw_evaluacion")
    extension = pd.concat([extension, nuevas], ignore_index=True)
    extension.to_csv(RUTA_EXTENSION, index=False)
    todos = con_extension()
resultados = todos

# Avisos de skimage en la grilla extendida (ajuste)
extension_ajuste = extension[extension["id"].isin(imagenes_ajuste["id"])]
print('\nAvisos "probability range outside [0, 1]" de skimage (grilla extendida, ajuste):')
for beta in sorted(extension_ajuste["parametro"].unique()):
    del_beta = extension_ajuste[extension_ajuste["parametro"] == beta]
    con_aviso = del_beta[del_beta["aviso"]]
    texto = (f"   beta {numero(beta):>6s}: {len(con_aviso):3d} de {len(del_beta)} segmentaciones "
             f"({con_aviso['id'].nunique()} imágenes)")
    if len(con_aviso):
        sin_aviso = del_beta[~del_beta["aviso"]]
        texto += (f"; de esas, vacías {(con_aviso['fraccion_ventana'] == 0).sum()}, "
                  f"ocupan >= 90 % de la ventana {(con_aviso['fraccion_ventana'] >= 0.9).sum()}; "
                  f"Dice medio con aviso {numero(con_aviso['dice'].mean(), 3)}, "
                  f"sin aviso {numero(sin_aviso['dice'].mean(), 3) if len(sin_aviso) else '—'}")
    print(texto)

print(f"Imágenes de ajuste: {ajuste['id'].nunique()}")
for metodo in METODOS:
    del_metodo = promedios[promedios["metodo"] == metodo]
    nombre_p = NOMBRE_PARAMETRO[metodo]
    print(f"\n  {metodo}: Dice medio y % de fracasos (Dice < {numero(UMBRAL_FRACASO, 1)}) en ajuste")
    ventanas = sorted(del_metodo["ventana"].unique())
    print(f"     {nombre_p:>10s}  " + "".join(f"   ventana {v:3d} px     " for v in ventanas))
    for parametro in sorted(del_metodo["parametro"].unique()):
        celdas = []
        for v in ventanas:
            c = del_metodo[(del_metodo["ventana"] == v) & (del_metodo["parametro"] == parametro)]
            if c.empty:
                celdas.append(f"{'—':>7s}{'':11s}  ")    # combinación no probada
                continue
            c = c.iloc[0]
            celdas.append(f"{numero(c['dice'], 3):>7s} ({numero(c['fracasos'], 1):>4s} %)  ")
        print(f"     {numero(parametro):>10s}     " + "   ".join(celdas))
    e = elegidos.loc[metodo]
    print(f"     -> elegida: ventana {int(e['ventana'])} px, {nombre_p} {numero(e['parametro'])} "
          f"(Dice medio {numero(e['dice'], 3)}, fracasos {numero(e['fracasos'], 1)} %; "
          f"entre las de Dice a menos de {numero(EMPATE, 2)} del mejor, la de menos fracasos)")

if sigue_subiendo:
    raise SystemExit("\nRandom Walker sigue mejorando en el beta más alto: no se elige ni se evalúa (ver la tabla).")

# Qué significa el beta elegido: peso de cruzar un salto = exp(−beta · salto² / (10 · desvío))
e = elegidos.loc["Random Walker"]
desvio_tipico = ajuste[(ajuste["metodo"] == "Random Walker") & (ajuste["ventana"] == e["ventana"])
                       ].drop_duplicates("id")["desvio"].median()
# Con beta alto los pesos son tan chicos que no entran en un float: se calculan
# como potencia de 10 (log10 del peso = −beta · salto² / (10 · desvío · ln 10)).
# skimage además le suma a cada peso un piso de 1e-10 (eps), así que ningún
# salto pesa menos que eso: el peso efectivo es 10^log + 1e-10.
EPS_RW = 1e-10
log_peso = {salto: -e["parametro"] * (salto / 255) ** 2 / (10 * desvio_tipico * np.log(10)) for salto in [9, 60]}
efectivo = {salto: 10 ** max(log_peso[salto], -300) + EPS_RW for salto in log_peso}
print(f"\n  Beta elegido = {numero(e['parametro'])}, con el desvío mediano de las ventanas de {int(e['ventana'])} px "
      f"en ajuste ({numero(desvio_tipico, 3)} en escala 0–1, {numero(255 * desvio_tipico, 1)} grises):")
print(f"     peso para cruzar un salto de  9 grises (speckle): 10^{numero(log_peso[9], 1)}  ->  efectivo {efectivo[9]:.1e}".replace(".", ","))
print(f"     peso para cruzar un salto de 60 grises (borde):   10^{numero(log_peso[60], 0)}  ->  efectivo {efectivo[60]:.1e}".replace(".", ","))
print(f"     (1 = no frena nada; piso de skimage = {EPS_RW:.0e}). Cruzar el borde cuesta "
      f"{numero(efectivo[9] / efectivo[60], 1)} veces más que un salto de speckle.")
if log_peso[9] < np.log10(EPS_RW) + 1:
    print("     -> Con este beta el speckle ya pesa casi lo mismo que un borde (los dos cerca del piso):")
    print("        el caminante solo avanza entre vecinos casi iguales (zonas que Lee dejó parejas).")

fig, ejes = plt.subplots(1, len(METODOS), figsize=(6 * len(METODOS), 4.5), sharey=True, squeeze=False)
for eje, metodo in zip(ejes[0], METODOS):
    del_metodo = promedios[promedios["metodo"] == metodo]
    parametros = sorted(del_metodo["parametro"].unique())
    mapa_color = plt.cm.viridis(np.linspace(0.1, 0.9, len(parametros)))
    for parametro, color in zip(parametros, mapa_color):
        linea = del_metodo[del_metodo["parametro"] == parametro].sort_values("ventana")
        eje.plot(linea["ventana"], linea["dice"], "o-", color=color,
                 label=f"{NOMBRE_PARAMETRO[metodo]} {numero(parametro)}")
    e = elegidos.loc[metodo]
    eje.plot(e["ventana"], e["dice"], "*", color="red", markersize=18, label="elegido")
    eje.set_xticks(sorted(del_metodo["ventana"].unique()))
    eje.set_xlabel("Ventana (px)")
    eje.set_title(metodo)
    eje.legend(fontsize=8)
    eje.spines[["top", "right"]].set_visible(False)
ejes[0, 0].set_ylabel("Dice medio (ajuste)")
plt.suptitle(f"Elección de parámetros con las {ajuste['id'].nunique()} imágenes de ajuste")
plt.tight_layout()
guardar_figura("02_ajuste_parametros.png")


# ---------------------------------------------------------------------------
# BLOQUE 2b. Diagnóstico: ¿qué error comete cada método? (SOLO ajuste)
# El Dice dice CUÁNTO se equivoca un método, pero no DE QUÉ FORMA. Antes de
# proponer una mejora separamos el error en dos partes, cada una como
# fracción del área de la lesión de referencia (así se comparan lesiones de
# distinto tamaño):
#   - lesión que quedó afuera = |referencia sin segmentación| / |referencia|
#     (el método se quedó CORTO: falsos negativos);
#   - tejido de más           = |segmentación sin referencia| / |referencia|
#     (el método se DERRAMÓ: falsos positivos).
# Y medimos si los dos métodos fallan en los mismos lugares:
#   - de la lesión que region growing deja afuera, qué fracción cubre Random
#     Walker (si es alta, uno completa al otro);
#   - de lo que Random Walker agrega por fuera de region growing, qué fracción
#     es lesión (si es alta, sumarlo trae más lesión que tejido sano).
# Cada método con sus parámetros elegidos en el bloque 2. Se calcula solo en
# ajuste: la decisión de combinarlos sale de acá, y la evaluación queda
# intacta para medir el resultado. Se guarda en diagnostico_ajuste.csv.
# Figura (02b): las dos partes del error por método, cada imagen como punto
# (corte contra derrame) y cuánto de lo que deja afuera region growing cubre
# Random Walker.
# ---------------------------------------------------------------------------
titulo("BLOQUE 2b. Diagnóstico: qué error comete cada método (subconjunto de ajuste)")

e_rg, e_rw = elegidos.loc["Region growing"], elegidos.loc["Random Walker"]
PARAMETROS_UNION = {"lado_rg": int(e_rg["ventana"]), "tolerancia": float(e_rg["parametro"]),
                    "lado_rw": int(e_rw["ventana"]), "beta": float(e_rw["parametro"])}
RUTA_DIAGNOSTICO = os.path.join(CARPETA_SALIDA, "diagnostico_ajuste.csv")
DERRAME_GRANDE = 0.5   # tejido de más mayor que media lesión


def diagnostico_una(fila):
    """Las dos partes del error de cada método (y de su unión) en una imagen."""
    limpia, con_lee, lesion = preparar(fila)
    clic, referencia = clic_y_referencia(lesion)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        union_m, rg, rw = segmentar_union(con_lee, clic, **PARAMETROS_UNION)
    area = referencia.sum()
    r = {"id": fila["id"], "clase": fila["clase"], **PARAMETROS_UNION}
    for nombre, m in [("rg", rg), ("rw", rw), ("union", union_m)]:
        r[f"afuera {nombre}"] = (referencia & ~m).sum() / area
        r[f"de mas {nombre}"] = (m & ~referencia).sum() / area
    falta_rg = referencia & ~rg               # lo que region growing dejó afuera
    agrega_rw = rw & ~rg                      # lo que Random Walker suma a region growing
    r["rw cubre"] = (rw & falta_rg).sum() / falta_rg.sum() if falta_rg.any() else np.nan
    r["agregado es lesion"] = (agrega_rw & referencia).sum() / agrega_rw.sum() if agrega_rw.any() else np.nan
    return [r]


diagnostico = None
if os.path.exists(RUTA_DIAGNOSTICO) and not RECALCULAR:
    guardado = pd.read_csv(RUTA_DIAGNOSTICO)
    mismos = all(k in guardado and np.isclose(guardado[k].iloc[0], v) for k, v in PARAMETROS_UNION.items())
    if set(guardado["id"]) == set(imagenes_ajuste["id"]) and mismos:
        diagnostico = guardado
        print(f"Diagnóstico leído de {RUTA_DIAGNOSTICO} (no se recalcula)")
if diagnostico is None:
    print(f"Calculando el diagnóstico en las {len(imagenes_ajuste)} imágenes de ajuste...")
    diagnostico = en_paralelo(diagnostico_una, imagenes_ajuste, os.path.join(CARPETA_SALIDA, "diagnostico_parcial.csv"))
    diagnostico.to_csv(RUTA_DIAGNOSTICO, index=False)
    print(f"Diagnóstico guardado en {RUTA_DIAGNOSTICO}")


def pct(x, decimales=0):
    return numero(100 * x, decimales) + " %"


NOMBRES_CORTOS = {"rg": "Region growing", "rw": "Random Walker", "union": "Unión"}
print(f"\n1) ¿De qué forma se equivoca cada método? Mediana sobre las {len(diagnostico)} imágenes de ajuste,")
print("   en % del área de la lesión de referencia:\n")
print(f"   {'':16}{'lesión que queda afuera':>25}{'tejido de más':>16}{'imágenes donde':>17}{'derrames':>11}")
print(f"   {'':16}{'(se queda corto)':>25}{'(se derrama)':>16}{'domina el corte':>17}{'grandes*':>11}")
for k in ["rg", "rw"]:
    afuera, demas = diagnostico[f"afuera {k}"], diagnostico[f"de mas {k}"]
    print(f"   {NOMBRES_CORTOS[k]:16}{pct(afuera.median()):>25}{pct(demas.median(), 1):>16}"
          f"{pct((afuera > demas).mean()):>17}{pct((demas > DERRAME_GRANDE).mean()):>11}")
print(f"   * tejido de más mayor que el {pct(DERRAME_GRANDE)} del área de la lesión")
print("   -> Los dos se quedan CORTOS: dejan afuera mucha más lesión que el tejido que agregan.")

cubre = diagnostico["rw cubre"].dropna()
es_lesion = diagnostico["agregado es lesion"].dropna()
print("\n2) ¿Fallan en los mismos lugares?")
print(f"   De la lesión que region growing deja afuera, Random Walker cubre en mediana el {pct(cubre.median())}"
      f" (en el {pct((cubre >= 0.5).mean())} de las imágenes cubre la mitad o más).")
print(f"   De lo que Random Walker agrega por fuera de region growing, en mediana el {pct(es_lesion.median())}"
      f" es lesión (es mayoría lesión en el {pct((es_lesion > 0.5).mean())} de las imágenes).")
print("   -> Se equivocan en lugares distintos: lo que a uno le falta, el otro lo suele tener.")
print("\n3) Conclusión: si el error dominante es quedarse corto y cada método deja afuera partes distintas,")
print("   juntarlos (la UNIÓN: lesión = lo que marque cualquiera de los dos) recupera lesión a cambio de")
print("   poco tejido de más. Es una hipótesis armada solo con ajuste; el bloque 2c la pone a prueba.")

# 02b: diagnóstico
fig, ejes = plt.subplots(1, 3, figsize=(18, 5.5))
eje = ejes[0]
x = np.arange(2)
for j, (k, color) in enumerate([("rg", "#c8553d"), ("rw", "#2a78b5")]):
    medianas = [diagnostico[f"afuera {k}"].median(), diagnostico[f"de mas {k}"].median()]
    q1 = [diagnostico[f"afuera {k}"].quantile(0.25), diagnostico[f"de mas {k}"].quantile(0.25)]
    q3 = [diagnostico[f"afuera {k}"].quantile(0.75), diagnostico[f"de mas {k}"].quantile(0.75)]
    barras = eje.bar(x + (j - 0.5) * 0.38, 100 * np.array(medianas), 0.36, color=color, label=NOMBRES_CORTOS[k],
                     yerr=100 * np.array([np.subtract(medianas, q1), np.subtract(q3, medianas)]), capsize=4)
    for b, m, arriba in zip(barras, medianas, q3):
        eje.text(b.get_x() + b.get_width() / 2, 100 * arriba + 1.5, pct(m, 1), ha="center", fontweight="bold")
eje.set_xticks(x, ["Lesión que queda afuera\n(se queda corto)", "Tejido de más\n(se derrama)"])
eje.set_ylabel("% del área de la lesión (mediana y cuartiles)")
eje.set_ylim(top=eje.get_ylim()[1] + 8)
eje.set_title("Los dos métodos se quedan cortos")
eje.legend()
eje = ejes[1]
limite = 1.0
for k, color in [("rg", "#c8553d"), ("rw", "#2a78b5")]:
    eje.scatter(100 * diagnostico[f"afuera {k}"].clip(upper=limite), 100 * diagnostico[f"de mas {k}"].clip(upper=limite),
                s=14, alpha=0.6, color=color, label=NOMBRES_CORTOS[k])
eje.plot([0, 100], [0, 100], "k--", linewidth=1)
eje.text(70, 8, "se queda corto", ha="center", fontsize=11)
eje.text(25, 85, "se derrama", ha="center", fontsize=11)
eje.set_xlabel("Lesión que queda afuera (%)")
eje.set_ylabel("Tejido de más (%, recortado en 100)")
eje.set_title("Cada punto = una imagen de ajuste")
eje.legend()
eje = ejes[2]
eje.hist(100 * cubre, bins=np.linspace(0, 100, 21), color="#2a78b5", edgecolor="white")
eje.axvline(100 * cubre.median(), color="k", linestyle="--", label=f"mediana {pct(cubre.median())}")
eje.set_xlabel("% de lo que region growing dejó afuera que cubre Random Walker")
eje.set_ylabel("Imágenes de ajuste")
eje.set_title("Fallan en lugares distintos")
eje.legend()
plt.suptitle("Diagnóstico con las imágenes de ajuste: por qué tiene sentido unir los dos métodos")
plt.tight_layout()
guardar_figura("02b_diagnostico.png", dpi=100)


# ---------------------------------------------------------------------------
# BLOQUE 2c. Unión de los dos métodos.
# El diagnóstico (2b) mostró que los dos métodos se quedan CORTOS y que
# dejan afuera partes distintas:
#   - Random Walker sigue mejor el borde, pero cuando falla se queda en una
#     región chica alrededor del clic;
#   - region growing casi nunca fracasa, pero se frena antes del borde.
# Por eso probamos la unión (lesión = lo que marque cualquiera de los dos,
# segmentar_union en segmentacion.py): se queda con lo más lejos que llegó
# cada uno. No tiene parámetros propios: cada método usa los elegidos arriba
# (con el ajuste), así que la unión queda definida sin mirar la evaluación.
# Se calcula en todas las imágenes con lesión (las máscaras se guardan en
# segmentaciones_union/ para el bloque 5) y se guarda el Dice de la unión y
# de cada método. Tarda (Random Walker con ventana grande): se guarda en
# dice_union.csv y se reusa si los parámetros no cambiaron.
# Además se vuelve a mirar el error partido en dos: la unión debería dejar
# afuera menos lesión a cambio de algo más de tejido (el costo: más derrames
# grandes, porque suma también los derrames de cada método).
# Figura (02c), con las imágenes de AJUSTE:
#   - Dice de Random Walker contra Dice de region growing, coloreado por el
#     Dice de la unión: los fracasos de Random Walker (abajo) quedan
#     rescatados por region growing;
#   - 3 ejemplos con los 3 contornos: uno donde Random Walker falla y region
#     growing lo rescata, uno donde Random Walker mejora el borde de region
#     growing, y la limitación: la peor unión (cuando fallan los dos, la unión
#     no puede arreglarlo).
# ---------------------------------------------------------------------------
titulo("BLOQUE 2c. Unión de region growing y Random Walker")

RUTA_UNION = os.path.join(CARPETA_SALIDA, "dice_union.csv")
CARPETA_UNION = os.path.join(CARPETA_SALIDA, "segmentaciones_union")
os.makedirs(CARPETA_UNION, exist_ok=True)
print("Parámetros (elegidos con ajuste): region growing ventana {lado_rg} px, tolerancia {tolerancia:g}; "
      "Random Walker ventana {lado_rw} px, beta {beta:g}".format(**PARAMETROS_UNION))

union = None
if os.path.exists(RUTA_UNION) and not RECALCULAR:
    guardada = pd.read_csv(RUTA_UNION)
    mismos = all(np.isclose(guardada[k].iloc[0], v) for k, v in PARAMETROS_UNION.items() if k in guardada)
    if set(guardada["id"]) == set(df["id"]) and mismos and set(PARAMETROS_UNION) <= set(guardada.columns):
        union = guardada
        print(f"Unión leída de {RUTA_UNION} (no se recalcula)")
if union is None:
    print(f"Calculando la unión en las {N} imágenes (tarda: Random Walker con ventana de "
          f"{PARAMETROS_UNION['lado_rw']} px)...")
    def union_una(fila):
        limpia, con_lee, lesion = preparar(fila)
        clic, referencia = clic_y_referencia(lesion)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")    # el aviso de rango de Random Walker con beta alto
            mascara_union, rg, rw = segmentar_union(con_lee, clic, **PARAMETROS_UNION)
        Image.fromarray((mascara_union * 255).astype(np.uint8)).save(
            os.path.join(CARPETA_UNION, fila["id"] + ".png"))
        return [{"id": fila["id"], "clase": fila["clase"],
                 "dice union": dice(mascara_union, referencia),
                 "dice rg": dice(rg, referencia), "dice rw": dice(rw, referencia),
                 "area union": int(mascara_union.sum()), "area rg": int(rg.sum()),
                 "area rw": int(rw.sum()), **PARAMETROS_UNION}]

    filas = en_paralelo(union_una, df, os.path.join(CARPETA_SALIDA, "union_parcial.csv")).to_dict("records")
    union = pd.DataFrame(filas)
    union.to_csv(RUTA_UNION, index=False)
    print(f"Unión guardada en {RUTA_UNION}")
union = union.drop(columns="subconjunto", errors="ignore").merge(df[["id", "subconjunto"]], on="id")

union_ajuste = union[union["subconjunto"] == "ajuste"]
falla_rw = union_ajuste["dice rw"] < UMBRAL_FRACASO
print(f"\nEn ajuste ({len(union_ajuste)} imágenes):")
print(f"  Dice medio: region growing {numero(union_ajuste['dice rg'].mean(), 3)}, Random Walker "
      f"{numero(union_ajuste['dice rw'].mean(), 3)}, unión {numero(union_ajuste['dice union'].mean(), 3)}")
print(f"  Random Walker fracasa (Dice < {numero(UMBRAL_FRACASO, 1)}) en {falla_rw.sum()} imágenes; en esas, su área "
      f"es en mediana el {numero(100 * (union_ajuste.loc[falla_rw, 'area rw'] / union_ajuste.loc[falla_rw, 'area rg']).median(), 0)} % "
      f"de la de region growing (se queda corto), y la unión tiene Dice medio "
      f"{numero(union_ajuste.loc[falla_rw, 'dice union'].mean(), 3)}")
print(f"  Fracasos: region growing {numero(100 * (union_ajuste['dice rg'] < UMBRAL_FRACASO).mean(), 1)} %, "
      f"Random Walker {numero(100 * falla_rw.mean(), 1)} %, "
      f"unión {numero(100 * (union_ajuste['dice union'] < UMBRAL_FRACASO).mean(), 1)} %")

print("\n  ¿Se cumplió lo que predijo el diagnóstico? Mediana en ajuste, en % del área de la lesión:")
print(f"  {'':16}{'lesión afuera':>15}{'tejido de más':>15}{'derrames grandes':>18}")
for k in ["rg", "rw", "union"]:
    afuera, demas = diagnostico[f"afuera {k}"], diagnostico[f"de mas {k}"]
    print(f"  {NOMBRES_CORTOS[k]:16}{pct(afuera.median()):>15}{pct(demas.median(), 1):>15}"
          f"{pct((demas > DERRAME_GRANDE).mean()):>18}")
print("  -> La unión deja afuera menos lesión que cualquiera de los dos; el costo es más tejido de más y")
print("     más derrames grandes (suma los derrames de los dos). El balance lo dice el Dice de arriba.")

# 02c: por qué funciona la unión (ajuste)
los_dos_andan = (union_ajuste["dice rg"] >= 0.5) & (union_ajuste["dice rw"] >= 0.5)
ejemplos = {
    "Random Walker falla, RG lo rescata": union_ajuste.loc[falla_rw].sort_values("dice union", ascending=False)["id"].iloc[0],
    "Random Walker mejora el borde": union_ajuste.loc[los_dos_andan].assign(
        g=union_ajuste["dice union"] - union_ajuste["dice rg"]).sort_values("g", ascending=False)["id"].iloc[0],
}
ejemplos["Limitación: los dos fallan"] = union_ajuste.sort_values("dice union")["id"].iloc[0]
fig = plt.figure(figsize=(6 * (1 + len(ejemplos)), 5.5))
eje = fig.add_subplot(1, 1 + len(ejemplos), 1)
puntos = eje.scatter(union_ajuste["dice rg"], union_ajuste["dice rw"], c=union_ajuste["dice union"],
                     cmap="viridis", vmin=0, vmax=1, s=14)
eje.plot([0, 1], [0, 1], "k--", linewidth=1)
eje.set_xlabel("Dice region growing")
eje.set_ylabel("Dice Random Walker")
eje.set_title("Cada punto = una imagen de ajuste\n(color = Dice de la unión)")
plt.colorbar(puntos, ax=eje, fraction=0.046)
for k, (nombre, id_ejemplo) in enumerate(ejemplos.items(), start=2):
    limpia, con_lee, lesion = preparar(df[df["id"] == id_ejemplo].iloc[0])
    clic, referencia = clic_y_referencia(lesion)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mascara_union, rg, rw = segmentar_union(con_lee, clic, **PARAMETROS_UNION)
    zona = ventana_alrededor(con_lee.shape, clic, int(1.2 * max(1, np.sqrt((referencia | mascara_union).sum())) * 2))
    eje = fig.add_subplot(1, 1 + len(ejemplos), k)
    eje.imshow(con_lee[zona], cmap="gray", vmin=0, vmax=255)
    for mascara, color, grosor in [(mascara_union, "yellow", 3), (referencia, "lime", 1.5),
                                   (rg, "red", 1.2), (rw, "deepskyblue", 1.2)]:
        if mascara[zona].any():
            eje.contour(mascara[zona], levels=[0.5], colors=color, linewidths=grosor)
    fila_u = union_ajuste.set_index("id").loc[id_ejemplo]
    eje.set_title(f"{nombre}: {id_ejemplo}\nDice RG {numero(fila_u['dice rg'], 2)}, RW {numero(fila_u['dice rw'], 2)}, "
                  f"unión {numero(fila_u['dice union'], 2)}", fontsize=10)
    eje.axis("off")
plt.suptitle("Unión (amarillo grueso): verde = manual, rojo = region growing, celeste = Random Walker")
plt.tight_layout()
guardar_figura("02c_union.png", dpi=100)



# ---------------------------------------------------------------------------
# BLOQUE 3. Evaluación (SOLO con el subconjunto de evaluación).
# Dice = 2·|A∩B| / (|A| + |B|), con A = segmentación y B = lesión de
# referencia. 1 = coinciden exacto; 0 = no se tocan.
# Tabla con Dice medio y mediano, % de imágenes con Dice >= 0,8 (buena
# segmentación) y % con Dice < 0,2 (fracaso), ordenada de mayor a menor.
# Incluye la unión (bloque 2c). Después, el mejor método contra cada uno de
# los otros con Wilcoxon pareado (las mismas imágenes con los dos métodos).
# Figura extra (03b): los métodos y la unión sobre una misma imagen de evaluación, la
# de Dice mediano del mejor método (un caso típico, ni el mejor ni el peor).
# ---------------------------------------------------------------------------
titulo("BLOQUE 3. Evaluación (subconjunto de evaluación)")

evaluacion = resultados[resultados["subconjunto"] == "evaluación"]
partes = []
for metodo in METODOS:
    e = elegidos.loc[metodo]
    partes.append(evaluacion[(evaluacion["metodo"] == metodo) & (evaluacion["ventana"] == e["ventana"])
                             & (evaluacion["parametro"] == e["parametro"])])
dice_eval = pd.concat(partes).pivot(index="id", columns="metodo", values="dice")
dice_eval["Unión"] = union.set_index("id").loc[dice_eval.index, "dice union"]
METODOS_EVAL = METODOS + ["Unión"]
info_eval = evaluacion.drop_duplicates("id").set_index("id").loc[dice_eval.index]
clase_eval = info_eval["clase"]

tabla = pd.DataFrame({
    "método": METODOS_EVAL,
    "Dice medio": [dice_eval[m].mean() for m in METODOS_EVAL],
    "Dice mediano": [dice_eval[m].median() for m in METODOS_EVAL],
    "% Dice >= 0,8": [100 * (dice_eval[m] >= 0.8).mean() for m in METODOS_EVAL],
    "% Dice < 0,2": [100 * (dice_eval[m] < 0.2).mean() for m in METODOS_EVAL],
}).sort_values("Dice medio", ascending=False).reset_index(drop=True)
tabla.to_csv(os.path.join(CARPETA_SALIDA, "tabla_evaluacion.csv"), index=False)

print(f"Imágenes de evaluación: {len(dice_eval)}\n")
print(tabla.to_string(index=False, formatters={
    "Dice medio": lambda v: numero(v, 3), "Dice mediano": lambda v: numero(v, 3),
    "% Dice >= 0,8": lambda v: numero(v, 1) + " %", "% Dice < 0,2": lambda v: numero(v, 1) + " %"}))

orden = list(tabla["método"])
fig, eje = plt.subplots(figsize=(10, 5))
eje.violinplot([dice_eval[m] for m in orden], showmedians=True)
eje.set_xticks(range(1, len(orden) + 1))
eje.set_xticklabels(orden)
eje.set_ylabel("Dice")
eje.set_ylim(0, 1)
eje.set_title(f"Dice por método (evaluación, n = {len(dice_eval)} imágenes; línea = mediana)")
plt.tight_layout()
guardar_figura("03_violines_dice.png")

mejor = orden[0]
print(f"\nMejor método: {mejor}. Comparación con Wilcoxon pareado (mismas imágenes):")
for otro in orden[1:]:
    estadistico, p = wilcoxon(dice_eval[mejor], dice_eval[otro])
    print(f"  vs. {otro:18s} n = {len(dice_eval)}   media {mejor} = {numero(dice_eval[mejor].mean(), 3)}   "
          f"media {otro} = {numero(dice_eval[otro].mean(), 3)}   W = {numero(estadistico, 1)}   {formato_p(p)}")
    print(f"  {mejor} tiene mayor Dice en el {numero(100 * (dice_eval[mejor] > dice_eval[otro]).mean(), 1)} % "
          f"de las imágenes; {otro}, en el {numero(100 * (dice_eval[otro] > dice_eval[mejor]).mean(), 1)} %")

# 03b: los métodos sobre una imagen típica
ordenadas = dice_eval[mejor].sort_values()
id_tipica = ordenadas.index[len(ordenadas) // 2]
limpia, con_lee, lesion = preparar(df[df["id"] == id_tipica].iloc[0])
clic, referencia = clic_y_referencia(lesion)
lado_mayor = int(max(elegidos["ventana"]))
ventana_fig = ventana_alrededor(con_lee.shape, clic, lado_mayor)
fig, ejes = plt.subplots(1, len(METODOS_EVAL), figsize=(5.5 * len(METODOS_EVAL), 5.5), squeeze=False)
for eje, metodo in zip(ejes[0], METODOS_EVAL):
    if metodo == "Unión":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            completa, _, _ = segmentar_union(con_lee, clic, **PARAMETROS_UNION)
    else:
        e = elegidos.loc[metodo]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            completa, _ = segmentar_completa(metodo, con_lee, clic, int(e["ventana"]), e["parametro"])
    eje.imshow(con_lee[ventana_fig], cmap="gray", vmin=0, vmax=255)
    eje.contour(referencia[ventana_fig], levels=[0.5], colors="lime", linewidths=1.5)
    if completa[ventana_fig].any():
        eje.contour(completa[ventana_fig], levels=[0.5], colors="red", linewidths=1.5)
    eje.set_title(f"{metodo}: Dice = {numero(dice(completa, referencia), 3)}")
    eje.axis("off")
plt.suptitle(f"{id_tipica} (Dice mediano de {mejor}). Verde = manual, rojo = método")
plt.tight_layout()
guardar_figura("03b_metodos_ejemplo.png", dpi=100)


# ---------------------------------------------------------------------------
# BLOQUE 4. Benignas vs. malignas, para cada método y la unión.
# ¿Cada método segmenta igual de bien las dos clases? Mann-Whitney.
# Figuras:
#   04a: Dice de cada método en benignas y malignas.
#   04b: Dice de cada método según el tamaño de la lesión (área en píxeles,
#        escala log). Muestra si los fracasos se concentran en lesiones chicas
#        o grandes.
# ---------------------------------------------------------------------------
titulo("BLOQUE 4. Benignas vs. malignas")

COLORES_CLASE = {"benign": "#2a78b5", "malignant": "#c8553d"}
rng_puntos = np.random.default_rng(0)
print("Test: Mann-Whitney U (dos colas)")
fig, ejes = plt.subplots(1, len(orden), figsize=(6 * len(orden), 5), sharey=True)
for eje, metodo in zip(ejes, orden):
    benignas = dice_eval.loc[clase_eval == "benign", metodo]
    malignas = dice_eval.loc[clase_eval == "malignant", metodo]
    _, p = mannwhitneyu(benignas, malignas)
    print(f"  {metodo}: benignas n = {len(benignas)}, Dice medio = {numero(benignas.mean(), 3)};  "
          f"malignas n = {len(malignas)}, Dice medio = {numero(malignas.mean(), 3)};  {formato_p(p)}")
    valores = [benignas.to_numpy(), malignas.to_numpy()]
    eje.boxplot(valores, widths=0.5, showfliers=False, medianprops={"color": "black", "linewidth": 2})
    for k, (clase, v) in enumerate(zip(["benign", "malignant"], valores), start=1):
        eje.scatter(k + rng_puntos.uniform(-0.18, 0.18, len(v)), v, s=8, alpha=0.45,
                    color=COLORES_CLASE[clase], edgecolors="none")
    eje.set_xticks([1, 2], [f"benign\n(n = {len(benignas)})", f"malignant\n(n = {len(malignas)})"])
    eje.set_ylim(0, 1)
    eje.set_title(f"{metodo} (Mann-Whitney: {formato_p(p)})")
    eje.spines[["top", "right"]].set_visible(False)
ejes[0].set_ylabel("Dice")
plt.suptitle("Dice por clase (evaluación)")
plt.tight_layout()
guardar_figura("04a_dice_por_clase.png")

fig, ejes = plt.subplots(1, len(orden), figsize=(7 * len(orden), 5), sharey=True)
for eje, metodo in zip(ejes, orden):
    for clase in ["benign", "malignant"]:
        ids = clase_eval.index[clase_eval == clase]
        eje.scatter(info_eval.loc[ids, "area"], dice_eval.loc[ids, metodo], s=10, alpha=0.5,
                    color=COLORES_CLASE[clase], edgecolors="none", label=clase)
    eje.set_xscale("log")
    eje.set_ylim(0, 1)
    eje.set_xlabel("Área de la lesión de referencia (píxeles, escala log)")
    eje.set_title(metodo)
    eje.legend()
    eje.spines[["top", "right"]].set_visible(False)
ejes[0].set_ylabel("Dice")
plt.suptitle("Dice según el tamaño de la lesión (evaluación)")
plt.tight_layout()
guardar_figura("04b_dice_vs_tamanio.png")


# ---------------------------------------------------------------------------
# BLOQUE 5. Mejores y peores segmentaciones, y guardado para el paso 6.
# Guardamos la segmentación del mejor método de cada imagen con lesión como
# PNG (blanco = lesión) en outputs/paso5_segmentacion/segmentaciones/ (la usa
# el paso 6). Si el mejor es la unión, se copian las del bloque 2c (ya
# calculadas); si no, se segmenta con el método y sus parámetros.
# parametros_elegidos.csv guarda los parámetros de los dos métodos y cuál es
# el final (columna "final"), para que la interfaz segmente igual.
# Figura: las 3 mejores y las 3 peores del subconjunto de evaluación, con el
# contorno manual (verde) y el propio (rojo), mostrando la ventana del método.
# ---------------------------------------------------------------------------
titulo(f"BLOQUE 5. Segmentaciones del mejor método ({mejor})")

ruta_parametros = os.path.join(CARPETA_SALIDA, "parametros_elegidos.csv")
(elegidos.reset_index()[["metodo", "ventana", "parametro"]].assign(final=mejor)
 .to_csv(ruta_parametros, index=False))
print(f"Parámetros de los dos métodos y método final ({mejor}) guardados en {ruta_parametros} (los usa la interfaz)")
para_figura = {}
ids_figura = list(ordenadas.index[-3:][::-1]) + list(ordenadas.index[:3])
lado_figura = max(PARAMETROS_UNION["lado_rg"], PARAMETROS_UNION["lado_rw"]) if mejor == "Unión" \
    else int(elegidos.loc[mejor, "ventana"])

for _, fila in df.iterrows():
    if mejor == "Unión":
        shutil.copy(os.path.join(CARPETA_UNION, fila["id"] + ".png"),
                    os.path.join(CARPETA_SEGMENTACIONES, fila["id"] + ".png"))
        if fila["id"] not in ids_figura:
            continue
        limpia, con_lee, lesion = preparar(fila)
        clic, referencia = clic_y_referencia(lesion)
        completa = np.array(Image.open(os.path.join(CARPETA_UNION, fila["id"] + ".png"))) > 0
    else:
        limpia, con_lee, lesion = preparar(fila)
        clic, referencia = clic_y_referencia(lesion)
        completa, _ = segmentar_completa(mejor, con_lee, clic, lado_figura, elegidos.loc[mejor, "parametro"])
        Image.fromarray((completa * 255).astype(np.uint8)).save(
            os.path.join(CARPETA_SEGMENTACIONES, fila["id"] + ".png"))
    if fila["id"] in ids_figura:
        ventana = ventana_alrededor(limpia.shape, clic, lado_figura)
        para_figura[fila["id"]] = (limpia[ventana], referencia[ventana], completa[ventana])
print(f"{N} segmentaciones guardadas en {CARPETA_SEGMENTACIONES}/")

fig, ejes = plt.subplots(2, 3, figsize=(14, 9.5))
for eje, id_imagen in zip(ejes.ravel(), ids_figura):
    imagen, referencia, propia = para_figura[id_imagen]
    eje.imshow(imagen, cmap="gray", vmin=0, vmax=255)
    eje.contour(referencia, levels=[0.5], colors="lime", linewidths=1.5)
    if propia.any():
        eje.contour(propia, levels=[0.5], colors="red", linewidths=1.5)
    eje.set_title(f"{id_imagen}: Dice = {numero(dice_eval.loc[id_imagen, mejor], 3)}", fontsize=10)
    eje.axis("off")
plt.suptitle(f"{mejor}: 3 mejores (arriba) y 3 peores (abajo). Verde = manual, rojo = propia")
plt.tight_layout()
guardar_figura("05_mejores_y_peores.png", dpi=110)