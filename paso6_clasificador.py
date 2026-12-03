# paso6_clasificador.py
# Clasificar las lesiones en benignas y malignas con 6 descriptores y dos
# modelos de aprendizaje automático distintos:
#   - regresión logística (lineal: suma pesada de los descriptores);
#   - Random Forest (no lineal: muchos árboles de decisión que votan).
# Los descriptores se calculan dos veces:
#   A) con la máscara manual (lo mejor que se puede lograr con estos descriptores);
#   B) con nuestra segmentación del paso 5 (lo que pasaría en un uso real).
# Se usan las imágenes con lesión (benignas y malignas), limpias de marcas.
# Se corre desde la carpeta del proyecto:  python3 paso6_clasificador.py
# Imprime los resultados en la terminal y guarda las figuras en outputs/paso6_clasificador/.
#
# Necesita los pasos 1, 2 y 5: usa las imágenes válidas y los grupos de
# repetidas del paso 1, las imágenes limpias del paso 2 y las segmentaciones
# del paso 5.
#
# Bloques:
#   1. Duplicados (para que la validación cruzada no los separe)
#   2. Descriptores (los 5 de antes + la textura wavelet)
#   3. Mirar los descriptores
#   4. Los dos clasificadores, con los mismos pliegues
#   5. Comparación de los dos modelos (bootstrap)
#   6. Qué aporta la textura wavelet
#   7. Sesgo de las máscaras manuales
#
# Figuras:
#   01_duplicados.png            correlación de las huellas y % de pares de la misma clase por rango
#   02_wavelet_ejemplo.png       energía wavelet por nivel en una benigna y una maligna
#   03_boxplots.png              cada descriptor por clase, A y B
#   03b_correlacion_descriptores.png  correlación de Spearman entre descriptores, A y B
#   03c_A_vs_B.png               cada descriptor con la máscara manual contra con nuestra segmentación
#   04_roc.png                   curvas ROC de los dos modelos, A y B
#   04b_importancia.png          importancia por permutación de cada descriptor, los dos modelos
#   04c_coeficientes_logistica.png  peso de cada descriptor en la regresión logística, A y B
#   04d_matrices_confusion.png   aciertos y errores con el umbral de sensibilidad >= 0,9
#   04e_probabilidades.png       probabilidad de maligna que da cada modelo, por clase
#   04f_logistica_vs_forest.png  probabilidad de un modelo contra la del otro, imagen por imagen
#   05_bootstrap_modelos.png     diferencia de AUC Random Forest − logística (bootstrap)
#   06_aporte_wavelet.png        AUC con y sin la textura wavelet, pliegue por pliegue
#   07_iou_elipse.png            IoU de las máscaras manuales con su elipse, por clase
# Tabla:
#   descriptores.csv             los 6 descriptores de cada imagen, A y B, con su grupo de duplicados

import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # no abrir ventanas: solo guardar archivos
import matplotlib.pyplot as plt
from PIL import Image
from scipy import ndimage
from scipy.sparse.csgraph import connected_components
from scipy.stats import mannwhitneyu
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score, roc_curve

from comun import armar_tabla, agregar_grupos, cargar_limpia
from descriptores import (huella, mancha_del_clic, descriptores, textura_wavelet,
                          energias_wavelet, iou_elipse)

CARPETA_SALIDA = "outputs/paso6_clasificador"
CARPETA_SEGMENTACIONES = "outputs/paso5_segmentacion/segmentaciones"
os.makedirs(CARPETA_SALIDA, exist_ok=True)

df = agregar_grupos(armar_tabla())    # sin las imágenes con etiqueta contradictoria (paso 1)
df = df[df["clase"] != "normal"].reset_index(drop=True)   # imágenes con lesión
df = df.rename(columns={"grupo": "grupo_paso1"})          # grupos de repetidas del paso 1
df["maligna"] = (df["clase"] == "malignant").astype(int)

DESCRIPTORES_BASE = ["circularidad", "alto/ancho", "ecogenicidad", "sombra", "homogeneidad"]
DESCRIPTORES = DESCRIPTORES_BASE + ["textura wavelet"]
TABLAS = ["A (manual)", "B (nuestra)"]
SEMILLA = 13
N_BOOTSTRAP = 2000

COLORES_CLASE = {"benign": "#2a78b5", "malignant": "#c8553d"}
COLORES_TABLA = {"A (manual)": "tab:green", "B (nuestra)": "tab:orange"}


# ---------------------------------------------------------------------------
# Los dos modelos. Cada entrada es una función que crea un modelo nuevo sin
# entrenar (así cada pliegue arranca de cero).
# - Regresión logística: estandarización (cada descriptor con media 0 y
#   desvío 1, para que ninguno pese más por su escala) y class_weight
#   "balanced" (las malignas son menos, así que cada una pesa más).
#   Es lineal: la probabilidad depende de una suma pesada de los descriptores.
# - Random Forest: 500 árboles de decisión, cada uno entrenado con una muestra
#   al azar de las imágenes y probando en cada corte un subconjunto al azar de
#   descriptores; la probabilidad es el promedio de los votos. Es no lineal:
#   puede combinar descriptores ("alto/ancho alto Y sombra baja").
#     - min_samples_leaf = 5: cada hoja tiene al menos 5 imágenes, para que
#       los árboles no memoricen imágenes sueltas (con ~630 imágenes, hojas de
#       1 imagen sobreajustan).
#     - class_weight "balanced", igual que la logística.
#     - No necesita estandarizar: los árboles cortan por umbrales, la escala
#       de cada descriptor no importa.
#   Los hiperparámetros quedan fijos (no se ajustan) para no tener que
#   elegirlos con los mismos datos con los que se evalúa.
# ---------------------------------------------------------------------------
MODELOS = {
    "Regresión logística": lambda: make_pipeline(
        StandardScaler(), LogisticRegression(class_weight="balanced")),
    "Random Forest": lambda: RandomForestClassifier(
        n_estimators=500, min_samples_leaf=5, class_weight="balanced",
        random_state=SEMILLA, n_jobs=-1),
}
COLORES_MODELO = {"Regresión logística": "#7b5ea7", "Random Forest": "#2e9c6a"}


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


def media_desvio(valores, decimales=3):
    return f"{numero(np.mean(valores), decimales)} ± {numero(np.std(valores), decimales)}"


def guardar_figura(nombre, dpi=120):
    """Guarda la figura actual en la carpeta de salida, la cierra e imprime la ruta."""
    ruta = os.path.join(CARPETA_SALIDA, nombre)
    plt.savefig(ruta, dpi=dpi)
    plt.close()
    print(f"Figura guardada en {ruta}")


def sensibilidad_especificidad(y, probabilidad, umbral):
    """Sensibilidad = malignas detectadas / malignas; especificidad = benignas bien dadas / benignas."""
    prediccion = probabilidad >= umbral
    sensibilidad = (prediccion & (y == 1)).sum() / (y == 1).sum()
    especificidad = (~prediccion & (y == 0)).sum() / (y == 0).sum()
    return sensibilidad, especificidad


# ---------------------------------------------------------------------------
# Recorrido de las imágenes con lesión: se calcula todo de una vez.
# - Clic: el mismo que en el paso 5 (el punto más adentro de la máscara manual).
# - Huella para los duplicados (bloque 1).
# - Descriptores A (máscara manual) y B (segmentación del paso 5), en los dos
#   casos con la mancha que contiene el clic (bloque 2).
# - IoU de la máscara manual con su elipse equivalente (bloque 7).
# ---------------------------------------------------------------------------
titulo(f"Procesando las {len(df)} imágenes con lesión (tarda unos minutos)")


def los_6_descriptores(img, mascara):
    """Los 5 descriptores de descriptores() más la textura wavelet."""
    valores = descriptores(img, mascara)
    valores["textura wavelet"] = textura_wavelet(img, mascara)
    return valores


huellas = []
filas_A, filas_B, ious = [], [], []
segmentacion_vacia = []
for numero_imagen, (_, fila) in enumerate(df.iterrows(), start=1):
    limpia, lesion = cargar_limpia(fila)     # imagen limpia guardada por el paso 2
    huellas.append(huella(limpia).ravel())

    clic = np.unravel_index(np.argmax(ndimage.distance_transform_edt(lesion)), lesion.shape)
    manual = mancha_del_clic(lesion, clic)
    nuestra = np.array(Image.open(os.path.join(CARPETA_SEGMENTACIONES, fila["id"] + ".png"))) > 0
    nuestra = mancha_del_clic(nuestra, clic)

    filas_A.append(los_6_descriptores(limpia, manual))
    ious.append(iou_elipse(manual))
    segmentacion_vacia.append(not nuestra.any())
    filas_B.append(los_6_descriptores(limpia, nuestra) if nuestra.any() else {d: np.nan for d in DESCRIPTORES})

    if numero_imagen % 100 == 0:
        print(f"  {numero_imagen} de {len(df)}", flush=True)

A = pd.DataFrame(filas_A)
B = pd.DataFrame(filas_B)
df["segmentacion vacia"] = segmentacion_vacia
df["iou elipse"] = ious


# ---------------------------------------------------------------------------
# BLOQUE 1. Duplicados.
# En el paso 1 vimos imágenes casi iguales (la misma lesión, otra toma). Si
# una queda en entrenamiento y otra en prueba, el clasificador "ya la vio" y
# el resultado sale optimista. Por eso las agrupamos y nunca las separamos.
# - Huella de cada imagen (descriptores.py): imagen de 64x64 menos su versión
#   suavizada con un gaussiano σ = 4.
# - Correlación de Pearson entre las huellas de todos los pares de imágenes.
# - Dos imágenes son duplicadas si r >= 0,4, y los grupos se unen en cadena:
#   si A se parece a B y B a C, las tres van al mismo grupo.
# - Además se suman los grupos de repetidas del paso 1 (miniaturas de 32x32,
#   r >= 0,95, revisados a ojo): dos imágenes van juntas si CUALQUIERA de los
#   dos métodos las junta. Para la validación cruzada conviene juntar de más
#   (solo achica un poco la cantidad de grupos) antes que separar repetidas
#   (eso infla el resultado).
# Figura (01): distribución de r entre todos los pares, con el umbral, y el %
# de pares de la misma clase en cada rango de r.
# ---------------------------------------------------------------------------
titulo("BLOQUE 1. Duplicados")

UMBRAL_DUPLICADO = 0.4
H = np.array(huellas)
H = (H - H.mean(axis=1, keepdims=True)) / H.std(axis=1, keepdims=True)
correlacion = H @ H.T / H.shape[1]           # Pearson entre todos los pares
grupo_paso1 = df["grupo_paso1"].to_numpy()
duplicadas_huella = correlacion >= UMBRAL_DUPLICADO
duplicadas = duplicadas_huella | (grupo_paso1[:, None] == grupo_paso1[None, :])
np.fill_diagonal(duplicadas, False)
np.fill_diagonal(duplicadas_huella, False)
_, grupos_huella = connected_components(duplicadas_huella, directed=False)
_, grupos = connected_components(duplicadas, directed=False)
df["grupo"] = grupos

# Justificación del umbral: si dos imágenes son la misma lesión, tienen que
# ser de la misma clase. Para cada rango de r miramos qué % de los pares es
# de la misma clase y lo comparamos con el % esperado por azar (dos imágenes
# cualesquiera elegidas al azar). Donde el % se despega del azar y se acerca
# al 100 %, los pares parecidos son en su mayoría duplicados reales.
i, j = np.triu_indices(len(df), k=1)            # todos los pares, cada uno una vez
r_pares = correlacion[i, j]
clases = df["clase"].to_numpy()
misma_clase = clases[i] == clases[j]
n_ben, n_mal = (clases == "benign").sum(), (clases == "malignant").sum()
n_total = len(clases)
azar = (n_ben * (n_ben - 1) + n_mal * (n_mal - 1)) / (n_total * (n_total - 1))

print(f"% de pares de la misma clase según r (esperado por azar: {numero(100 * azar, 1)} %)")
print(f"  {'rango de r':12s} {'pares':>8s} {'% misma clase':>15s}")
limites = [-np.inf, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9, np.inf]
nombres_rangos = ["< 0,2", "0,2–0,3", "0,3–0,4", "0,4–0,5", "0,5–0,7", "0,7–0,9", ">= 0,9"]
porcentajes_rango, n_rango = [], []
for desde, hasta, nombre_rango in zip(limites[:-1], limites[1:], nombres_rangos):
    en_rango = (r_pares >= desde) & (r_pares < hasta)
    porcentajes_rango.append(100 * misma_clase[en_rango].mean() if en_rango.any() else np.nan)
    n_rango.append(en_rango.sum())
    porcentaje = numero(porcentajes_rango[-1], 1) + " %" if en_rango.any() else "-"
    print(f"  {nombre_rango:12s} {en_rango.sum():>8d} {porcentaje:>15s}")
print()

tamanio_grupo = df["grupo"].map(df["grupo"].value_counts())
print(f"Imágenes con al menos un duplicado (huella con r >= {numero(UMBRAL_DUPLICADO, 1)}, o paso 1): {(tamanio_grupo > 1).sum()}")
print(f"Grupos de duplicados (2 o más imágenes): {df.loc[tamanio_grupo > 1, 'grupo'].nunique()}")
print(f"Grupo más grande: {tamanio_grupo.max()} imágenes")
print(f"(Solo con la huella: {len(set(grupos_huella))} grupos; solo con el paso 1: {len(set(grupo_paso1))} grupos; "
      f"juntando los dos: {df['grupo'].nunique()} grupos para {len(df)} imágenes.)")

# 01: r de todos los pares y % de la misma clase por rango
fig, ejes = plt.subplots(1, 2, figsize=(14, 4.5))
ejes[0].hist(r_pares, bins=100, color="#5a5a5a")
ejes[0].axvline(UMBRAL_DUPLICADO, color="tab:red", linestyle="--", label=f"umbral = {numero(UMBRAL_DUPLICADO, 1)}")
ejes[0].set_yscale("log")
ejes[0].set_xlabel("Correlación r entre las huellas de dos imágenes")
ejes[0].set_ylabel("Cantidad de pares (escala log)")
ejes[0].set_title(f"r entre todos los pares ({len(r_pares)})")
ejes[0].legend()
barras = ejes[1].bar(nombres_rangos, porcentajes_rango, color="#2a78b5")
for barra, n in zip(barras, n_rango):
    if not np.isnan(barra.get_height()):
        ejes[1].text(barra.get_x() + barra.get_width() / 2, barra.get_height() + 1, f"n={n}", ha="center", fontsize=8)
ejes[1].axhline(100 * azar, color="black", linestyle=":", label=f"azar = {numero(100 * azar, 1)} %")
ejes[1].set_ylim(0, 110)
ejes[1].set_xlabel("Rango de r")
ejes[1].set_ylabel("% de pares de la misma clase")
ejes[1].set_title("Donde los pares son duplicados reales, casi todos son de la misma clase")
ejes[1].legend(loc="lower right")
for eje in ejes:
    eje.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
guardar_figura("01_duplicados.png")


# ---------------------------------------------------------------------------
# BLOQUE 2. Los 6 descriptores (explicados en descriptores.py).
# Los 5 de siempre (circularidad, alto/ancho, ecogenicidad, sombra,
# homogeneidad GLCM) más la textura wavelet: energía de detalle de los niveles
# 2 y 3 de la transformada wavelet estacionaria, lesión ÷ anillo.
# Sobre la imagen limpia SIN filtrar, con A) la máscara manual y B) nuestra
# segmentación del paso 5. Solo imágenes con segmentación no vacía (si nuestra
# segmentación quedó vacía, B no tiene descriptores) y con todos los
# descriptores calculables. Mostramos la mediana por clase.
# Figura (02): para la benigna y la maligna más "típicas" (textura wavelet A
# más cerca de la mediana de su clase), la imagen y la energía de detalle de
# cada nivel, con el contorno de la lesión.
# ---------------------------------------------------------------------------
titulo("BLOQUE 2. Descriptores (mediana por clase)")

sin_nan = A[DESCRIPTORES].notna().all(axis=1) & B[DESCRIPTORES].notna().all(axis=1)
usar = ~df["segmentacion vacia"] & sin_nan
print(f"Excluidas por segmentación vacía: {df['segmentacion vacia'].sum()}")
print(f"Excluidas por algún descriptor no calculable (sombra fuera de la imagen): "
      f"{(~df['segmentacion vacia'] & ~sin_nan).sum()}")
print(f"Imágenes usadas: {usar.sum()}")

datos = df[usar].reset_index(drop=True)
A = A[usar].reset_index(drop=True)
B = B[usar].reset_index(drop=True)
y = datos["maligna"].to_numpy()
grupos = datos["grupo"].to_numpy()
X_tablas = {"A (manual)": A, "B (nuestra)": B}

tabla_descriptores = pd.concat([datos[["id", "clase", "grupo"]], A.add_prefix("A "),
                                B.add_prefix("B ")], axis=1)
tabla_descriptores.to_csv(os.path.join(CARPETA_SALIDA, "descriptores.csv"), index=False)
print(f"Descriptores guardados en {os.path.join(CARPETA_SALIDA, 'descriptores.csv')}")

for nombre, tabla in X_tablas.items():
    print(f"\n{nombre}")
    medianas = tabla.groupby(datos["clase"]).median().T
    print(medianas.to_string(formatters={c: (lambda v: numero(v, 3)) for c in medianas.columns}))

# 02: ejemplo de la textura wavelet
fig, ejes = plt.subplots(2, 4, figsize=(17, 8.5))
for fila_eje, clase in zip(ejes, ["benign", "malignant"]):
    de_la_clase = datos.index[datos["clase"] == clase]
    valores = A.loc[de_la_clase, "textura wavelet"]
    indice = (valores - valores.median()).abs().idxmin()
    limpia, lesion = cargar_limpia(datos.loc[indice])
    clic = np.unravel_index(np.argmax(ndimage.distance_transform_edt(lesion)), lesion.shape)
    manual = mancha_del_clic(lesion, clic)
    filas, columnas = np.where(ndimage.binary_dilation(manual, iterations=30))
    recorte = (slice(filas.min(), filas.max() + 1), slice(columnas.min(), columnas.max() + 1))
    energias = energias_wavelet(limpia[recorte])
    contorno = manual[recorte]

    fila_eje[0].imshow(limpia[recorte], cmap="gray", vmin=0, vmax=255)
    fila_eje[0].set_title(f"{datos.loc[indice, 'id']}\ntextura wavelet = {numero(valores[indice], 2)}")
    for nivel, eje in enumerate(fila_eje[1:], start=1):
        eje.imshow(np.log10(energias[nivel - 1] + 1), cmap="magma")
        eje.set_title(f"Energía de detalle, nivel {nivel} (~{2 ** nivel} px)"
                      + ("\n(casi todo speckle)" if nivel == 1 else "\n(entra al descriptor)"))
    for eje in fila_eje:
        eje.contour(contorno, levels=[0.5], colors="cyan", linewidths=1)
        eje.axis("off")
plt.suptitle("Textura wavelet: energía de detalle por escala (log), lesión en celeste. "
             "Descriptor = energía de niveles 2 y 3 en la lesión ÷ en el anillo")
plt.tight_layout()
guardar_figura("02_wavelet_ejemplo.png", dpi=100)


# ---------------------------------------------------------------------------
# BLOQUE 3. Mirar los descriptores (las imágenes usadas).
# - AUC benigna/maligna de cada descriptor solo: la probabilidad de que una
#   maligna al azar tenga un valor más alto que una benigna al azar.
#   0,5 = no separa; cerca de 1 = más alto en malignas; cerca de 0 = más bajo
#   en malignas (separa igual, hacia el otro lado).
# - Correlación de Spearman entre los 6 (si dos están muy correlacionados,
#   miden casi lo mismo). En particular: ¿la textura wavelet repite a la
#   homogeneidad GLCM o agrega algo?
# Figuras:
#   03:  boxplots por clase, A y B.
#   03b: la correlación de Spearman como mapa de colores, A y B.
#   03c: cada descriptor con la máscara manual (A) contra con nuestra
#        segmentación (B), un punto por imagen. Si caen sobre la diagonal,
#        nuestra segmentación da el mismo descriptor que la manual.
# ---------------------------------------------------------------------------
titulo("BLOQUE 3. AUC de cada descriptor y correlación")

auc_descriptores = pd.DataFrame({nombre: [roc_auc_score(y, tabla[d]) for d in DESCRIPTORES]
                                 for nombre, tabla in X_tablas.items()}, index=DESCRIPTORES)
print(f"AUC benigna/maligna (n = {len(y)} imágenes: {(y == 0).sum()} benignas, {(y == 1).sum()} malignas):")
print(auc_descriptores.to_string(formatters={c: (lambda v: numero(v, 3)) for c in auc_descriptores.columns}))

for nombre, tabla in X_tablas.items():
    print(f"\nCorrelación de Spearman entre descriptores, {nombre}:")
    rho = tabla.corr(method="spearman")
    print(rho.to_string(formatters={c: (lambda v: numero(v, 2)) for c in rho.columns}))

# 03: boxplots
fig, ejes = plt.subplots(2, len(DESCRIPTORES), figsize=(21, 8))
for i, (nombre, tabla) in enumerate(X_tablas.items()):
    for j, d in enumerate(DESCRIPTORES):
        valores = [tabla.loc[datos["clase"] == c, d] for c in ["benign", "malignant"]]
        cajas = ejes[i, j].boxplot(valores, widths=0.5, patch_artist=True, showfliers=False)
        for caja, clase in zip(cajas["boxes"], ["benign", "malignant"]):
            caja.set_facecolor(COLORES_CLASE[clase])
            caja.set_alpha(0.6)
        ejes[i, j].set_xticks([1, 2], ["benignas", "malignas"])
        ejes[i, j].set_title(f"{d} - {nombre}\nAUC = {numero(auc_descriptores.loc[d, nombre], 3)}", fontsize=10)
        ejes[i, j].spines[["top", "right"]].set_visible(False)
plt.suptitle(f"Descriptores por clase (n = {len(y)}; sin valores extremos)")
plt.tight_layout()
guardar_figura("03_boxplots.png", dpi=110)

# 03b: correlación entre descriptores
fig, ejes = plt.subplots(1, 2, figsize=(15, 6.2))
for eje, (nombre, tabla) in zip(ejes, X_tablas.items()):
    rho = tabla[DESCRIPTORES].corr(method="spearman").to_numpy()
    imagen = eje.imshow(rho, cmap="RdBu_r", vmin=-1, vmax=1)
    for a in range(len(DESCRIPTORES)):
        for b in range(len(DESCRIPTORES)):
            eje.text(b, a, numero(rho[a, b], 2), ha="center", va="center", fontsize=9,
                     color="white" if abs(rho[a, b]) > 0.6 else "black")
    eje.set_xticks(range(len(DESCRIPTORES)), DESCRIPTORES, rotation=30, ha="right")
    eje.set_yticks(range(len(DESCRIPTORES)), DESCRIPTORES if eje is ejes[0] else [])
    eje.set_title(nombre)
fig.subplots_adjust(left=0.12, right=0.86, bottom=0.22, wspace=0.05)
plt.colorbar(imagen, ax=ejes, fraction=0.025, label="ρ de Spearman")
plt.suptitle("Correlación entre descriptores (cerca de ±1 = miden casi lo mismo)")
guardar_figura("03b_correlacion_descriptores.png")

# 03c: A contra B, descriptor por descriptor
fig, ejes = plt.subplots(1, len(DESCRIPTORES), figsize=(26, 4.6))
for eje, d in zip(ejes, DESCRIPTORES):
    for clase in ["benign", "malignant"]:
        cuales = (datos["clase"] == clase).to_numpy()
        eje.scatter(A.loc[cuales, d], B.loc[cuales, d], s=8, alpha=0.5, color=COLORES_CLASE[clase],
                    edgecolors="none", label=clase)
    bajo = min(A[d].min(), B[d].min())
    alto = max(A[d].max(), B[d].max())
    eje.plot([bajo, alto], [bajo, alto], "k--", linewidth=1)
    rho_ab = A[d].corr(B[d], method="spearman")
    eje.set_title(f"{d}  (ρ = {numero(rho_ab, 2)})", fontsize=10)
    eje.set_xlabel("A (máscara manual)")
    eje.spines[["top", "right"]].set_visible(False)
ejes[0].set_ylabel("B (nuestra segmentación)")
ejes[0].legend(fontsize=8)
plt.suptitle("Cuánto cambia cada descriptor al usar nuestra segmentación en vez de la manual (diagonal = igual)")
plt.tight_layout()
guardar_figura("03c_A_vs_B.png")


# ---------------------------------------------------------------------------
# BLOQUE 4. Los dos clasificadores, con los 6 descriptores, para A y para B.
# Validación cruzada: StratifiedGroupKFold de 5 pliegues (semilla 13), con
# los grupos de duplicados (un grupo queda entero en un solo pliegue) y la
# misma proporción de clases en cada pliegue. LOS MISMOS pliegues para los dos
# modelos y para A y B: así toda comparación es pareada (mismas imágenes).
# En cada pliegue:
#   - se entrena con los otros 4 y se evalúa en el que queda (cada imagen se
#     evalúa una sola vez, con un modelo que no la vio);
#   - umbral de sensibilidad: se elige SOLO con los 4 pliegues de entrenamiento.
#     Con ellos se hace otra validación cruzada interna (5 pliegues, también
#     agrupada), cada imagen recibe una probabilidad de un modelo que no la vio,
#     y se toma el umbral más alto que detecta al menos el 90 % de las malignas
#     (sensibilidad >= 0,90). Ese umbral se aplica al pliegue de prueba.
#     En diagnóstico se prefiere no dejar pasar malignas aunque haya más
#     falsas alarmas.
#   - importancia por permutación (en el pliegue de prueba): se mezclan al azar
#     los valores de un descriptor (20 veces) y se mide cuánto baja el AUC.
#     Si baja mucho, el modelo depende de ese descriptor. Sirve para los dos
#     modelos (el Random Forest no tiene coeficientes), así se comparan igual.
# Se reporta, para cada modelo y para A y B, la media ± desvío de los 5 pliegues de:
#   - AUC;
#   - sensibilidad y especificidad con umbral 0,5 y con el umbral de sensibilidad;
#   - importancia de cada descriptor (y los coeficientes de la logística:
#     descriptor estandarizado, + = empuja hacia maligna, − = hacia benigna).
# Figuras:
#   04:  curvas ROC (predicciones de los 5 pliegues juntas), un panel por tabla.
#   04b: importancia por permutación, los dos modelos, A y B.
#   04c: coeficientes de la logística, A y B.
#   04d: matrices de confusión con el umbral de sensibilidad >= 0,9.
#   04e: probabilidad de maligna por clase (cuanto menos se superponen las
#        dos clases, mejor separa el modelo).
#   04f: probabilidad de la logística contra la del Random Forest, imagen por
#        imagen (B). Si caen sobre la diagonal, los dos modelos opinan igual.
# ---------------------------------------------------------------------------
titulo("BLOQUE 4. Los dos clasificadores (validación cruzada de 5 pliegues)")

validacion = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
pliegues = list(validacion.split(A, y, groups=grupos))     # los mismos para todo
print("Imágenes de prueba en cada pliegue (benignas / malignas): "
      + "   ".join(f"{(y[i_pru] == 0).sum()} / {(y[i_pru] == 1).sum()}" for _, i_pru in pliegues))


def umbral_sensibilidad_90(crear_modelo, X, y_ent, grupos_ent):
    """Umbral más alto con sensibilidad >= 0,90, con las probabilidades de una
    validación cruzada interna agrupada de 5 pliegues (solo datos de entrenamiento)."""
    probabilidad_afuera = np.zeros(len(y_ent))
    for i_ent, i_val in validacion.split(X, y_ent, groups=grupos_ent):
        modelo = crear_modelo().fit(X[i_ent], y_ent[i_ent])
        probabilidad_afuera[i_val] = modelo.predict_proba(X[i_val])[:, 1]
    _, sensibilidades, umbrales = roc_curve(y_ent, probabilidad_afuera)
    return umbrales[sensibilidades >= 0.90].max()


def validar(crear_modelo, X, con_umbral=True, con_importancia=True):
    """Corre la validación cruzada con los pliegues fijos. Devuelve un
    diccionario con la probabilidad de cada imagen (de un modelo que no la vio)
    y las métricas de cada pliegue."""
    r = {"probabilidad": np.zeros(len(y)), "prediccion 90": np.zeros(len(y), dtype=bool),
         "auc": [], "umbral": [], "sens 0,5": [], "espec 0,5": [], "sens 90": [], "espec 90": [],
         "importancia": [], "coeficientes": []}
    for i_ent, i_pru in pliegues:
        modelo = crear_modelo().fit(X[i_ent], y[i_ent])
        p = modelo.predict_proba(X[i_pru])[:, 1]
        r["probabilidad"][i_pru] = p
        r["auc"].append(roc_auc_score(y[i_pru], p))
        s, e = sensibilidad_especificidad(y[i_pru], p, 0.5)
        r["sens 0,5"].append(s)
        r["espec 0,5"].append(e)
        if con_umbral:
            umbral = umbral_sensibilidad_90(crear_modelo, X[i_ent], y[i_ent], grupos[i_ent])
            r["umbral"].append(umbral)
            r["prediccion 90"][i_pru] = p >= umbral
            s, e = sensibilidad_especificidad(y[i_pru], p, umbral)
            r["sens 90"].append(s)
            r["espec 90"].append(e)
        if con_importancia:
            perm = permutation_importance(modelo, X[i_pru], y[i_pru], scoring="roc_auc",
                                          n_repeats=20, random_state=SEMILLA)
            r["importancia"].append(perm.importances_mean)
        if hasattr(modelo, "steps"):          # la logística (pipeline) tiene coeficientes
            r["coeficientes"].append(modelo[-1].coef_[0])
    r["importancia"] = np.array(r["importancia"])
    r["coeficientes"] = np.array(r["coeficientes"])
    return r


resultados = {}      # resultados[(modelo, tabla)]
for nombre_modelo, crear_modelo in MODELOS.items():
    for nombre_tabla, tabla in X_tablas.items():
        print(f"\nEntrenando {nombre_modelo}, {nombre_tabla}...", flush=True)
        r = validar(crear_modelo, tabla[DESCRIPTORES].to_numpy())
        resultados[(nombre_modelo, nombre_tabla)] = r
        print(f"  AUC = {media_desvio(r['auc'])}   (5 pliegues juntos: "
              f"{numero(roc_auc_score(y, r['probabilidad']), 3)})")
        print(f"  Umbral 0,5:                    sensibilidad = {media_desvio(r['sens 0,5'])}   "
              f"especificidad = {media_desvio(r['espec 0,5'])}")
        print(f"  Umbral de sensibilidad >= 0,9: sensibilidad = {media_desvio(r['sens 90'])}   "
              f"especificidad = {media_desvio(r['espec 90'])}")
        print(f"     (umbral elegido en cada pliegue: {', '.join(numero(u, 3) for u in r['umbral'])})")
        print("  Importancia por permutación (cuánto baja el AUC al mezclar el descriptor):")
        for k, d in enumerate(DESCRIPTORES):
            print(f"     {d:16s} {media_desvio(r['importancia'][:, k], 3)}")
        if len(r["coeficientes"]):
            print("  Coeficientes (descriptores estandarizados; + = hacia maligna, − = hacia benigna):")
            for k, d in enumerate(DESCRIPTORES):
                print(f"     {d:16s} {media_desvio(r['coeficientes'][:, k], 2)}")

# Tabla resumen
print("\nResumen (media de los 5 pliegues):")
print(f"  {'modelo':22s} {'tabla':12s} {'AUC':>6s} {'sens 0,5':>9s} {'espec 0,5':>10s} {'sens 90':>8s} {'espec 90':>9s}")
for (nombre_modelo, nombre_tabla), r in resultados.items():
    print(f"  {nombre_modelo:22s} {nombre_tabla:12s} {numero(np.mean(r['auc'])):>6s} "
          f"{numero(np.mean(r['sens 0,5'])):>9s} {numero(np.mean(r['espec 0,5'])):>10s} "
          f"{numero(np.mean(r['sens 90'])):>8s} {numero(np.mean(r['espec 90'])):>9s}")

# 04: curvas ROC
fig, ejes = plt.subplots(1, 2, figsize=(13, 6))
for eje, nombre_tabla in zip(ejes, TABLAS):
    for nombre_modelo in MODELOS:
        p = resultados[(nombre_modelo, nombre_tabla)]["probabilidad"]
        fpr, tpr, _ = roc_curve(y, p)
        eje.plot(fpr, tpr, color=COLORES_MODELO[nombre_modelo], linewidth=2,
                 label=f"{nombre_modelo}: AUC = {numero(roc_auc_score(y, p), 3)}")
    eje.plot([0, 1], [0, 1], color="gray", linestyle="--", label="azar")
    eje.set_xlabel("1 − especificidad (falsas alarmas)")
    eje.set_ylabel("Sensibilidad (malignas detectadas)")
    eje.set_title(nombre_tabla)
    eje.legend(loc="lower right")
    eje.spines[["top", "right"]].set_visible(False)
plt.suptitle(f"Curvas ROC, validación cruzada (5 pliegues juntos, n = {len(y)})")
plt.tight_layout()
guardar_figura("04_roc.png")

# 04b: importancia por permutación
fig, ejes = plt.subplots(1, 2, figsize=(15, 5), sharey=True)
posiciones = np.arange(len(DESCRIPTORES))
for eje, nombre_tabla in zip(ejes, TABLAS):
    for desplazamiento, nombre_modelo in zip([-0.2, 0.2], MODELOS):
        imp = resultados[(nombre_modelo, nombre_tabla)]["importancia"]
        eje.bar(posiciones + desplazamiento, imp.mean(axis=0), width=0.4, yerr=imp.std(axis=0), capsize=4,
                color=COLORES_MODELO[nombre_modelo], label=nombre_modelo)
    eje.axhline(0, color="black", linewidth=1)
    eje.set_xticks(posiciones, DESCRIPTORES, rotation=20, ha="right")
    eje.set_title(nombre_tabla)
    eje.spines[["top", "right"]].set_visible(False)
ejes[0].set_ylabel("Caída del AUC al mezclar el descriptor")
ejes[0].legend()
plt.suptitle("Importancia por permutación: de qué descriptores depende cada modelo (media ± desvío de 5 pliegues)")
plt.tight_layout()
guardar_figura("04b_importancia.png")

# 04c: coeficientes de la logística
fig, eje = plt.subplots(figsize=(10, 4.5))
for desplazamiento, nombre_tabla in zip([-0.2, 0.2], TABLAS):
    c = resultados[("Regresión logística", nombre_tabla)]["coeficientes"]
    eje.bar(posiciones + desplazamiento, c.mean(axis=0), width=0.4, yerr=c.std(axis=0), capsize=4,
            color=COLORES_TABLA[nombre_tabla], label=nombre_tabla)
eje.axhline(0, color="black", linewidth=1)
eje.set_xticks(posiciones, DESCRIPTORES)
eje.set_ylabel("Coeficiente (descriptor estandarizado)")
eje.set_title("Regresión logística: + empuja hacia maligna, − hacia benigna (media ± desvío de 5 pliegues)")
eje.legend()
eje.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
guardar_figura("04c_coeficientes_logistica.png")

# 04d: matrices de confusión con el umbral de sensibilidad >= 0,9
fig, ejes = plt.subplots(2, 2, figsize=(11, 9.5))
for fila_eje, nombre_modelo in zip(ejes, MODELOS):
    for eje, nombre_tabla in zip(fila_eje, TABLAS):
        pred = resultados[(nombre_modelo, nombre_tabla)]["prediccion 90"]
        matriz = np.array([[((y == 0) & ~pred).sum(), ((y == 0) & pred).sum()],
                           [((y == 1) & ~pred).sum(), ((y == 1) & pred).sum()]])
        eje.imshow(matriz / matriz.sum(axis=1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        for a in range(2):
            for b in range(2):
                porcentaje = 100 * matriz[a, b] / matriz[a].sum()
                eje.text(b, a, f"{matriz[a, b]}\n({numero(porcentaje, 1)} %)", ha="center", va="center",
                         fontsize=12, color="white" if porcentaje > 60 else "black")
        eje.set_xticks([0, 1], ["dice benigna", "dice maligna"])
        eje.set_yticks([0, 1], ["es benigna", "es maligna"])
        eje.set_title(f"{nombre_modelo}, {nombre_tabla}")
plt.suptitle("Con el umbral de sensibilidad >= 0,9 (5 pliegues juntos; % sobre cada fila)")
plt.tight_layout()
guardar_figura("04d_matrices_confusion.png")

# 04e: probabilidad de maligna por clase
fig, ejes = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
bins = np.linspace(0, 1, 26)
for fila_eje, nombre_modelo in zip(ejes, MODELOS):
    for eje, nombre_tabla in zip(fila_eje, TABLAS):
        r = resultados[(nombre_modelo, nombre_tabla)]
        for clase, valor in [("benign", 0), ("malignant", 1)]:
            eje.hist(r["probabilidad"][y == valor], bins=bins, alpha=0.6, color=COLORES_CLASE[clase],
                     density=True, label=clase)
        eje.axvline(0.5, color="black", linestyle="--", linewidth=1, label="umbral 0,5")
        eje.axvline(np.mean(r["umbral"]), color="tab:red", linestyle=":", linewidth=1.5,
                    label=f"umbral sens. 0,9 (≈ {numero(np.mean(r['umbral']), 2)})")
        eje.set_title(f"{nombre_modelo}, {nombre_tabla}")
        eje.spines[["top", "right"]].set_visible(False)
        eje.legend(fontsize=8)
for eje in ejes[1]:
    eje.set_xlabel("Probabilidad de maligna (de un modelo que no vio la imagen)")
plt.suptitle("Cuánto se separan las dos clases según cada modelo (cuanto menos se superponen, mejor)")
plt.tight_layout()
guardar_figura("04e_probabilidades.png")

# 04f: logística contra Random Forest, imagen por imagen
fig, ejes = plt.subplots(1, 2, figsize=(12, 5.8))
for eje, nombre_tabla in zip(ejes, TABLAS):
    p_log = resultados[("Regresión logística", nombre_tabla)]["probabilidad"]
    p_rf = resultados[("Random Forest", nombre_tabla)]["probabilidad"]
    for clase, valor in [("benign", 0), ("malignant", 1)]:
        eje.scatter(p_log[y == valor], p_rf[y == valor], s=10, alpha=0.5, color=COLORES_CLASE[clase],
                    edgecolors="none", label=clase)
    eje.plot([0, 1], [0, 1], "k--", linewidth=1)
    rho = pd.Series(p_log).corr(pd.Series(p_rf), method="spearman")
    eje.set_title(f"{nombre_tabla} (ρ de Spearman = {numero(rho, 2)})")
    eje.set_xlabel("Probabilidad de maligna, regresión logística")
    eje.set_ylabel("Probabilidad de maligna, Random Forest")
    eje.legend(fontsize=8)
    eje.spines[["top", "right"]].set_visible(False)
plt.suptitle("¿Los dos modelos opinan lo mismo de cada imagen? (diagonal = igual)")
plt.tight_layout()
guardar_figura("04f_logistica_vs_forest.png")


# ---------------------------------------------------------------------------
# BLOQUE 5. Comparación de los dos modelos.
# Con solo 5 pliegues, comparar 5 AUC contra 5 AUC dice poco. Usamos bootstrap
# sobre las predicciones de la validación cruzada (cada imagen con la
# probabilidad de un modelo que no la vio):
#   - se sortean grupos de duplicados con reposición (no imágenes sueltas, así
#     las copias de una misma ecografía entran o salen juntas), 2000 veces;
#   - en cada sorteo se calcula el AUC de los dos modelos sobre las MISMAS
#     imágenes y su diferencia.
# El intervalo del 95 % (percentiles 2,5 y 97,5) dice cuánto puede variar el
# AUC por azar. Si el intervalo de la diferencia incluye el 0, no podemos
# decir que un modelo sea mejor que el otro.
# Figura (05): distribución de la diferencia de AUC (Random Forest − logística), A y B.
# ---------------------------------------------------------------------------
titulo("BLOQUE 5. Comparación de los dos modelos (bootstrap por grupos)")

rng = np.random.default_rng(SEMILLA)
grupos_unicos = np.unique(grupos)
imagenes_de = {g: np.where(grupos == g)[0] for g in grupos_unicos}
sorteos = []
while len(sorteos) < N_BOOTSTRAP:
    indices = np.concatenate([imagenes_de[g] for g in rng.choice(grupos_unicos, len(grupos_unicos))])
    if 0 < y[indices].sum() < len(indices):       # hacen falta las dos clases para el AUC
        sorteos.append(indices)


def auc_bootstrap(probabilidad):
    return np.array([roc_auc_score(y[s], probabilidad[s]) for s in sorteos])


def intervalo(valores):
    bajo, alto = np.percentile(valores, [2.5, 97.5])
    return f"[{numero(bajo, 3)}; {numero(alto, 3)}]"


diferencias_modelos = {}
for nombre_tabla in TABLAS:
    print(f"\n{nombre_tabla}")
    aucs = {}
    for nombre_modelo in MODELOS:
        p = resultados[(nombre_modelo, nombre_tabla)]["probabilidad"]
        aucs[nombre_modelo] = auc_bootstrap(p)
        print(f"  {nombre_modelo:22s} AUC = {numero(roc_auc_score(y, p), 3)}   IC 95 % {intervalo(aucs[nombre_modelo])}")
    diferencia = aucs["Random Forest"] - aucs["Regresión logística"]
    diferencias_modelos[nombre_tabla] = diferencia
    print(f"  Diferencia (Random Forest − logística) = {numero(np.median(diferencia), 3)}   "
          f"IC 95 % {intervalo(diferencia)}   "
          f"(Random Forest mejor en el {numero(100 * (diferencia > 0).mean(), 1)} % de los sorteos)")

# 05: diferencia de AUC entre modelos
fig, ejes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
for eje, nombre_tabla in zip(ejes, TABLAS):
    diferencia = diferencias_modelos[nombre_tabla]
    eje.hist(diferencia, bins=50, color=COLORES_TABLA[nombre_tabla], alpha=0.8)
    eje.axvline(0, color="black", linewidth=1.5, label="sin diferencia")
    for borde in np.percentile(diferencia, [2.5, 97.5]):
        eje.axvline(borde, color="tab:red", linestyle="--", linewidth=1)
    eje.set_title(f"{nombre_tabla}: IC 95 % {intervalo(diferencia)}")
    eje.set_xlabel("AUC Random Forest − AUC regresión logística")
    eje.legend()
    eje.spines[["top", "right"]].set_visible(False)
ejes[0].set_ylabel(f"Sorteos (de {N_BOOTSTRAP})")
plt.suptitle("Si el intervalo (rojo) incluye el 0, ningún modelo es claramente mejor")
plt.tight_layout()
guardar_figura("05_bootstrap_modelos.png")


# ---------------------------------------------------------------------------
# BLOQUE 6. ¿Qué aporta la textura wavelet?
# Se repite la validación cruzada (mismos pliegues) con los 5 descriptores de
# antes, sin la textura wavelet, y se compara el AUC con el de los 6.
#   - pliegue por pliegue (pareado: mismas imágenes de prueba);
#   - y con el mismo bootstrap del bloque 5 para la diferencia de AUC.
# Figura (06): AUC de cada pliegue con 5 y con 6 descriptores, unidos por una
# línea (si casi todas suben, la wavelet ayuda), para cada modelo y tabla.
# ---------------------------------------------------------------------------
titulo("BLOQUE 6. Qué aporta la textura wavelet (AUC con 6 descriptores − con 5)")

sin_wavelet = {}
for nombre_modelo, crear_modelo in MODELOS.items():
    for nombre_tabla, tabla in X_tablas.items():
        r5 = validar(crear_modelo, tabla[DESCRIPTORES_BASE].to_numpy(), con_umbral=False, con_importancia=False)
        sin_wavelet[(nombre_modelo, nombre_tabla)] = r5
        r6 = resultados[(nombre_modelo, nombre_tabla)]
        diferencia = auc_bootstrap(r6["probabilidad"]) - auc_bootstrap(r5["probabilidad"])
        suben = sum(a6 > a5 for a6, a5 in zip(r6["auc"], r5["auc"]))
        print(f"  {nombre_modelo:22s} {nombre_tabla:12s} AUC con 5 = {numero(np.mean(r5['auc']), 3)}   "
              f"con 6 = {numero(np.mean(r6['auc']), 3)}   sube en {suben} de 5 pliegues   "
              f"diferencia IC 95 % {intervalo(diferencia)}")

# 06: AUC con y sin la wavelet, pliegue por pliegue
fig, ejes = plt.subplots(1, 4, figsize=(18, 4.8), sharey=True)
for eje, (nombre_modelo, nombre_tabla) in zip(ejes, resultados):
    auc5 = sin_wavelet[(nombre_modelo, nombre_tabla)]["auc"]
    auc6 = resultados[(nombre_modelo, nombre_tabla)]["auc"]
    for a5, a6 in zip(auc5, auc6):
        eje.plot([0, 1], [a5, a6], "-o", color="tab:green" if a6 > a5 else "tab:red", alpha=0.7)
    eje.plot([0, 1], [np.mean(auc5), np.mean(auc6)], "-s", color="black", linewidth=2.5, markersize=8,
             label="media")
    eje.set_xticks([0, 1], ["5 descriptores", "+ textura wavelet"])
    eje.set_xlim(-0.3, 1.3)
    eje.set_title(f"{nombre_modelo}\n{nombre_tabla}", fontsize=10)
    eje.spines[["top", "right"]].set_visible(False)
ejes[0].set_ylabel("AUC del pliegue")
ejes[0].legend()
plt.suptitle("AUC de cada pliegue sin y con la textura wavelet (verde = sube, rojo = baja)")
plt.tight_layout()
guardar_figura("06_aporte_wavelet.png")


# ---------------------------------------------------------------------------
# BLOQUE 7. Sesgo de las máscaras manuales.
# Si quien dibujó las máscaras trazó las benignas como óvalos lisos y las
# malignas con más detalle, la circularidad de A estaría midiendo en parte el
# dibujo y no la lesión. Lo medimos con el IoU de cada máscara manual (la
# mancha del clic) con su elipse equivalente: cerca de 1 = casi una elipse.
# Comparamos benignas y malignas con Mann-Whitney (todas las imágenes con lesión).
# Figura (07): IoU con la elipse por clase.
# ---------------------------------------------------------------------------
titulo("BLOQUE 7. Sesgo de las máscaras: IoU con la elipse equivalente")

benignas = df.loc[df["clase"] == "benign", "iou elipse"]
malignas = df.loc[df["clase"] == "malignant", "iou elipse"]
_, p = mannwhitneyu(benignas, malignas)
print("Test: Mann-Whitney U (dos colas)")
print(f"  Benignas: n = {len(benignas)}, IoU mediano = {numero(benignas.median(), 3)}")
print(f"  Malignas: n = {len(malignas)}, IoU mediano = {numero(malignas.median(), 3)}")
print(f"  {formato_p(p)}")

rng_puntos = np.random.default_rng(0)
fig, eje = plt.subplots(figsize=(6, 5))
valores = [benignas.to_numpy(), malignas.to_numpy()]
eje.boxplot(valores, widths=0.5, showfliers=False, medianprops={"color": "black", "linewidth": 2})
for k, (clase, v) in enumerate(zip(["benign", "malignant"], valores), start=1):
    eje.scatter(k + rng_puntos.uniform(-0.18, 0.18, len(v)), v, s=8, alpha=0.45,
                color=COLORES_CLASE[clase], edgecolors="none")
eje.set_xticks([1, 2], [f"benign\n(n = {len(benignas)})", f"malignant\n(n = {len(malignas)})"])
eje.set_ylabel("IoU de la máscara manual con su elipse")
eje.set_title(f"¿Las máscaras benignas son más 'ovaladas'? ({formato_p(p)})")
eje.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
guardar_figura("07_iou_elipse.png")