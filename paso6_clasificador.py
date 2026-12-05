# paso6_clasificador.py
# Clasificar las lesiones en benignas y malignas con 5 descriptores (y el
# aspecto de la lesión resumido con PCA) y dos modelos de aprendizaje
# automático distintos:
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
#   2. Descriptores
#   3. Mirar los descriptores
#   4. Los dos clasificadores, con los mismos pliegues
#   5. Comparación de los dos modelos (bootstrap)
#   6. PCA del aspecto de la lesión (técnica novedosa)
#   7. Sesgo de las máscaras manuales (IoU con la elipse y solidez)
#
# Figuras:
#   01_duplicados.png            correlación de las huellas y % de pares de la misma clase por rango
#   02_boxplots.png              cada descriptor por clase, A y B
#   02b_correlacion_descriptores.png  correlación de Spearman entre descriptores, A y B
#   02c_A_vs_B.png               cada descriptor con la máscara manual contra con nuestra segmentación
#   03_roc.png                   curvas ROC de los dos modelos, A y B
#   03b_importancia.png          importancia por permutación de cada descriptor, los dos modelos
#   03c_coeficientes_logistica.png  peso de cada descriptor en la regresión logística, A y B
#   03d_matrices_confusion.png   aciertos y errores con el umbral de sensibilidad >= 0,9
#   03e_probabilidades.png       probabilidad de maligna que da cada modelo, por clase
#   03f_logistica_vs_forest.png  probabilidad de un modelo contra la del otro, imagen por imagen
#   04_bootstrap_modelos.png     diferencia de AUC Random Forest − logística (bootstrap)
#   06_pca_componentes.png       recortes de ejemplo, imagen media por clase y primeras componentes de la PCA
#   06b_pca_roc.png              curvas ROC con descriptores, con PCA y con los dos (B)
#   06c_pca_pliegues.png         AUC de cada pliegue con cada conjunto de variables
#   06d_pca_reconstruccion.png   varianza acumulada y recortes reconstruidos con 1, 3 y 10 componentes
#   06e_importancia_final.png    de qué variables depende el modelo final y cómo son sus componentes más usadas
#   06f_resumen_modelos.png      AUC (IC 95 %) de todas las combinaciones con nuestra segmentación y matriz de confusión del modelo final
#   07_sesgo_mascaras.png        IoU con la elipse y solidez de las máscaras, por clase (manual y nuestra)
# Tabla:
#   descriptores.csv             los 5 descriptores de cada imagen, A y B, con su grupo de duplicados
#   probabilidades_modelo_final.csv  probabilidad de maligna de cada imagen según el modelo final (validación cruzada)

import os
import warnings
# Aviso interno de scikit-learn (Random Forest en paralelo dentro de la
# importancia por permutación): no afecta los resultados, solo llena la terminal.
# Se silencia acá y también en los procesos paralelos (que heredan la variable
# de entorno PYTHONWARNINGS, no los filtros de este proceso).
os.environ["PYTHONWARNINGS"] = "ignore::UserWarning"
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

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
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score, roc_curve
from skimage.measure import regionprops

from comun import armar_tabla, agregar_grupos, cargar_limpia
from filtros import abanico
from descriptores import huella, mancha_del_clic, descriptores, iou_elipse

CARPETA_SALIDA = "outputs/paso6_clasificador"
CARPETA_SEGMENTACIONES = "outputs/paso5_segmentacion/segmentaciones"
os.makedirs(CARPETA_SALIDA, exist_ok=True)

df = agregar_grupos(armar_tabla())    # sin las imágenes con etiqueta contradictoria (paso 1)
df = df[df["clase"] != "normal"].reset_index(drop=True)   # imágenes con lesión
df = df.rename(columns={"grupo": "grupo_paso1"})          # grupos de repetidas del paso 1
df["maligna"] = (df["clase"] == "malignant").astype(int)

DESCRIPTORES = ["circularidad", "alto/ancho", "ecogenicidad", "sombra", "homogeneidad"]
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
# - IoU de la máscara manual con su elipse equivalente y solidez de las dos
#   máscaras (bloque 6).
# ---------------------------------------------------------------------------
titulo(f"Procesando las {len(df)} imágenes con lesión (tarda unos minutos)")

# Recorte del aspecto de la lesión para la PCA (bloque 6): un cuadrado centrado
# en la caja de la máscara, de lado 1,6 veces el tamaño de la lesión + 16 px
# (así entran el borde, el tejido de alrededor y parte de la sombra), achicado
# a 32 x 32 px. Solo se usa la máscara para ubicar el recorte (su centro y su
# tamaño), no su contorno. Lo que cae fuera del abanico (el negro sin señal,
# por ejemplo debajo de una lesión profunda) se rellena con la mediana del
# tejido del recorte, para que la PCA no confunda ese negro con sombra
# acústica (rellenar=False solo se usa como control en el bloque 6).
# Cada recorte se normaliza (media 0, desvío 1) para que no importe la
# ganancia ni el brillo general de la imagen.
LADO_RECORTE = 32


def recorte_lesion(img, mascara, dentro_abanico, rellenar=True):
    filas, columnas = np.where(mascara)
    centro_f, centro_c = (filas.min() + filas.max()) // 2, (columnas.min() + columnas.max()) // 2
    medio = int(0.8 * max(np.ptp(filas), np.ptp(columnas))) + 8
    ampliada = np.pad(img.astype(float), medio, mode="reflect")   # por si el cuadrado se sale de la imagen
    cuadrado = ampliada[centro_f:centro_f + 2 * medio, centro_c:centro_c + 2 * medio].copy()
    if rellenar:
        afuera = np.pad(~dentro_abanico, medio, mode="constant", constant_values=True)
        afuera = afuera[centro_f:centro_f + 2 * medio, centro_c:centro_c + 2 * medio]
        if (~afuera).any():
            cuadrado[afuera] = np.median(cuadrado[~afuera])
    chico = np.array(Image.fromarray(np.clip(cuadrado, 0, 255).astype(np.uint8)).resize(
        (LADO_RECORTE, LADO_RECORTE), Image.BILINEAR), dtype=float)
    return ((chico - chico.mean()) / (chico.std() + 1e-9)).ravel()



huellas = []
filas_A, filas_B, ious = [], [], []
solidez_manual, solidez_nuestra = [], []
recortes_A, recortes_B, recortes_B_sin_rellenar = [], [], []
segmentacion_vacia = []
for numero_imagen, (_, fila) in enumerate(df.iterrows(), start=1):
    limpia, lesion = cargar_limpia(fila)     # imagen limpia guardada por el paso 2
    huellas.append(huella(limpia).ravel())

    clic = np.unravel_index(np.argmax(ndimage.distance_transform_edt(lesion)), lesion.shape)
    manual = mancha_del_clic(lesion, clic)
    nuestra = np.array(Image.open(os.path.join(CARPETA_SEGMENTACIONES, fila["id"] + ".png"))) > 0
    nuestra = mancha_del_clic(nuestra, clic)

    filas_A.append(descriptores(limpia, manual))
    ious.append(iou_elipse(manual))
    solidez_manual.append(regionprops(manual.astype(np.uint8))[0].solidity)
    solidez_nuestra.append(regionprops(nuestra.astype(np.uint8))[0].solidity if nuestra.any() else np.nan)
    segmentacion_vacia.append(not nuestra.any())
    filas_B.append(descriptores(limpia, nuestra) if nuestra.any() else {d: np.nan for d in DESCRIPTORES})
    dentro = abanico(limpia)
    recortes_A.append(recorte_lesion(limpia, manual, dentro))
    vacio = np.full(LADO_RECORTE ** 2, np.nan)
    recortes_B.append(recorte_lesion(limpia, nuestra, dentro) if nuestra.any() else vacio)
    recortes_B_sin_rellenar.append(recorte_lesion(limpia, nuestra, dentro, rellenar=False) if nuestra.any() else vacio)

    if numero_imagen % 100 == 0:
        print(f"  {numero_imagen} de {len(df)}", flush=True)

A = pd.DataFrame(filas_A)
B = pd.DataFrame(filas_B)
df["segmentacion vacia"] = segmentacion_vacia
df["iou elipse"] = ious
df["solidez manual"] = solidez_manual
df["solidez nuestra"] = solidez_nuestra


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
# BLOQUE 2. Los 5 descriptores (explicados en descriptores.py): circularidad,
# alto/ancho, ecogenicidad, sombra y homogeneidad GLCM.
# Sobre la imagen limpia SIN filtrar, con A) la máscara manual y B) nuestra
# segmentación del paso 5. Solo imágenes con segmentación no vacía (si nuestra
# segmentación quedó vacía, B no tiene descriptores) y con todos los
# descriptores calculables. Mostramos la mediana por clase.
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
recortes = {"A (manual)": np.array(recortes_A)[usar.to_numpy()],
            "B (nuestra)": np.array(recortes_B)[usar.to_numpy()]}
recortes_B_sin_rellenar = np.array(recortes_B_sin_rellenar)[usar.to_numpy()]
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

# ---------------------------------------------------------------------------
# BLOQUE 3. Mirar los descriptores (las imágenes usadas).
# - AUC benigna/maligna de cada descriptor solo: la probabilidad de que una
#   maligna al azar tenga un valor más alto que una benigna al azar.
#   0,5 = no separa; cerca de 1 = más alto en malignas; cerca de 0 = más bajo
#   en malignas (separa igual, hacia el otro lado).
# - Correlación de Spearman entre los 5 (si dos están muy correlacionados,
#   miden casi lo mismo).
# Figuras:
#   02:  boxplots por clase, A y B.
#   02b: la correlación de Spearman como mapa de colores, A y B.
#   02c: cada descriptor con la máscara manual (A) contra con nuestra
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

# 02: boxplots
fig, ejes = plt.subplots(2, len(DESCRIPTORES), figsize=(18, 8))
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
guardar_figura("02_boxplots.png", dpi=110)

# 02b: correlación entre descriptores
fig, ejes = plt.subplots(1, 2, figsize=(13, 5.5))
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
guardar_figura("02b_correlacion_descriptores.png")

# 02c: A contra B, descriptor por descriptor
fig, ejes = plt.subplots(1, len(DESCRIPTORES), figsize=(22, 4.6))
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
guardar_figura("02c_A_vs_B.png")


# ---------------------------------------------------------------------------
# BLOQUE 4. Los dos clasificadores, con los 5 descriptores, para A y para B.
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
#   03:  curvas ROC (predicciones de los 5 pliegues juntas), un panel por tabla.
#   03b: importancia por permutación, los dos modelos, A y B.
#   03c: coeficientes de la logística, A y B.
#   03d: matrices de confusión con el umbral de sensibilidad >= 0,9.
#   03e: probabilidad de maligna por clase (cuanto menos se superponen las
#        dos clases, mejor separa el modelo).
#   03f: probabilidad de la logística contra la del Random Forest, imagen por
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
        if hasattr(modelo, "steps") and hasattr(modelo[-1], "coef_"):   # la logística con descriptores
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

# 03: curvas ROC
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
guardar_figura("03_roc.png")

# 03b: importancia por permutación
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
guardar_figura("03b_importancia.png")

# 03c: coeficientes de la logística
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
guardar_figura("03c_coeficientes_logistica.png")

# 03d: matrices de confusión con el umbral de sensibilidad >= 0,9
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
guardar_figura("03d_matrices_confusion.png")

# 03e: probabilidad de maligna por clase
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
guardar_figura("03e_probabilidades.png")

# 03f: logística contra Random Forest, imagen por imagen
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
guardar_figura("03f_logistica_vs_forest.png")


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
# Figura (04): distribución de la diferencia de AUC (Random Forest − logística), A y B.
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

# 04: diferencia de AUC entre modelos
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
guardar_figura("04_bootstrap_modelos.png")


# ---------------------------------------------------------------------------
# BLOQUE 6. PCA del aspecto de la lesión (técnica novedosa).
# Por qué: con nuestra segmentación, los descriptores que dependen del contorno
# (circularidad) casi no separan, y los de grises se diluyen cuando la máscara
# mete tejido (bloques 3 y 4). Buscamos información de la lesión que NO
# dependa de que el contorno salga exacto: su aspecto. Cada imagen se
# describe con un recorte de 32 x 32 px alrededor de la lesión (1024 valores;
# ver recorte_lesion), y la PCA resume esos 1024 valores en unas pocas
# componentes: las direcciones en las que los recortes varían más (como las
# "eigenfaces" de reconocimiento de caras).
# - La PCA se ajusta DENTRO de cada pliegue, solo con las imágenes de
#   entrenamiento (si se ajustara con todas, la prueba "se filtraría").
#   Para eso va dentro del modelo (ColumnTransformer: los descriptores pasan
#   igual, los 1024 píxeles pasan por la PCA).
# - Cantidad de componentes: N_COMPONENTES = 10, fijada de antemano (no se
#   elige mirando el resultado). Como control se muestra también 5 y 20.
# - Control de artefactos: lo que cae fuera del abanico se rellena con el
#   tejido (recorte_lesion). Como control se repite sin rellenar: si el
#   resultado no cambia, la PCA no está usando el negro de fuera de la imagen.
# - Tres conjuntos de variables, con los dos modelos, los mismos pliegues y el
#   mismo umbral de sensibilidad >= 0,9: descriptores solos (bloque 4), PCA
#   sola, y descriptores + PCA. Diferencia de AUC con los descriptores solos
#   con el bootstrap del bloque 5.
# Figuras:
#   06:  recortes de ejemplo de cada clase, imagen media de cada clase, su
#        diferencia (maligna − benigna) y las primeras 8 componentes (PCA con
#        todas las imágenes B, solo para mirar). Es el control clave: si las
#        componentes muestran la lesión, su borde o la sombra, la PCA aprende
#        de la lesión; si muestran bordes del abanico o patrones raros, sería
#        un artefacto.
#   06b: curvas ROC (B) con los tres conjuntos, los dos modelos.
#   06c: AUC de cada pliegue con los tres conjuntos, unidos por líneas.
#   06d: qué guarda la PCA: varianza acumulada según la cantidad de
#        componentes, y recortes reconstruidos con 1, 3 y 10 componentes.
#   06e: de qué depende el modelo final: importancia por permutación de los 5
#        descriptores y de cada componente, y cómo se ven las componentes más
#        importantes.
#   06f: resumen: AUC con IC 95 % de las 6 combinaciones (2 modelos x 3
#        conjuntos) con nuestra segmentación, y matriz de confusión del
#        modelo final con el umbral de sensibilidad >= 0,9.
# Modelo final: la combinación con mayor AUC con nuestra segmentación (B);
# sus probabilidades se guardan en probabilidades_modelo_final.csv.
# ---------------------------------------------------------------------------
titulo("BLOQUE 6. PCA del aspecto de la lesión (técnica novedosa)")

N_COMPONENTES = 10
n_descriptores = len(DESCRIPTORES)


def con_pca(crear_modelo, usar_descriptores, n_componentes=N_COMPONENTES):
    """Envuelve un modelo para que reciba [descriptores | 1024 píxeles] y,
    dentro de cada ajuste, pase los píxeles por la PCA (ajustada solo con los
    datos de entrenamiento de ese ajuste)."""
    def crear():
        partes = [("pca", PCA(n_components=n_componentes, random_state=SEMILLA),
                   list(range(n_descriptores, n_descriptores + LADO_RECORTE ** 2)))]
        if usar_descriptores:
            partes.insert(0, ("descriptores", "passthrough", list(range(n_descriptores))))
        return make_pipeline(ColumnTransformer(partes), crear_modelo())
    return crear


CONJUNTOS = ["descriptores", "PCA", "descriptores + PCA"]
resultados_pca = {}       # resultados_pca[(modelo, tabla, conjunto)]
for nombre_modelo, crear_modelo in MODELOS.items():
    for nombre_tabla, tabla in X_tablas.items():
        X = np.column_stack([tabla[DESCRIPTORES].to_numpy(), recortes[nombre_tabla]])
        resultados_pca[(nombre_modelo, nombre_tabla, "descriptores")] = resultados[(nombre_modelo, nombre_tabla)]
        for conjunto, usar_descriptores in [("PCA", False), ("descriptores + PCA", True)]:
            print(f"Entrenando {nombre_modelo}, {nombre_tabla}, {conjunto}...", flush=True)
            resultados_pca[(nombre_modelo, nombre_tabla, conjunto)] = validar(
                con_pca(crear_modelo, usar_descriptores), X, con_importancia=False)

print(f"\nAUC (media de 5 pliegues) y diferencia con los descriptores solos (bootstrap, IC 95 %), "
      f"{N_COMPONENTES} componentes:")
for nombre_tabla in TABLAS:
    print(f"\n{nombre_tabla}")
    for nombre_modelo in MODELOS:
        base = resultados_pca[(nombre_modelo, nombre_tabla, "descriptores")]
        for conjunto in CONJUNTOS:
            r = resultados_pca[(nombre_modelo, nombre_tabla, conjunto)]
            texto = (f"  {nombre_modelo:22s} {conjunto:20s} AUC = {numero(np.mean(r['auc']), 3)}   "
                     f"sens 0,9 -> espec = {numero(np.mean(r['espec 90']), 3)}")
            if conjunto != "descriptores":
                diferencia = auc_bootstrap(r["probabilidad"]) - auc_bootstrap(base["probabilidad"])
                suben = sum(a > b for a, b in zip(r["auc"], base["auc"]))
                texto += f"   diferencia {intervalo(diferencia)}, sube en {suben} de 5 pliegues"
            print(texto)

# Control: otra cantidad de componentes (regresión logística, B, descriptores + PCA)
X_B = np.column_stack([B[DESCRIPTORES].to_numpy(), recortes["B (nuestra)"]])
print("\nControl, regresión logística con B, descriptores + PCA, según la cantidad de componentes:")
for n in [5, N_COMPONENTES, 20]:
    r = validar(con_pca(MODELOS["Regresión logística"], True, n), X_B, con_umbral=False, con_importancia=False)
    print(f"  {n:2d} componentes: AUC = {numero(np.mean(r['auc']), 3)}")

# Control: sin rellenar lo de fuera del abanico (los dos modelos, B, descriptores + PCA)
X_B_sin = np.column_stack([B[DESCRIPTORES].to_numpy(), recortes_B_sin_rellenar])
print("\nControl de artefactos, B, descriptores + PCA: rellenando lo de fuera del abanico (como en el modelo) "
      "y sin rellenar:")
for nombre_modelo, crear_modelo in MODELOS.items():
    r_sin = validar(con_pca(crear_modelo, True), X_B_sin, con_umbral=False, con_importancia=False)
    r_con = resultados_pca[(nombre_modelo, "B (nuestra)", "descriptores + PCA")]
    print(f"  {nombre_modelo:22s} rellenando AUC = {numero(np.mean(r_con['auc']), 3)}   "
          f"sin rellenar AUC = {numero(np.mean(r_sin['auc']), 3)}")
print("  (si dan parecido, el negro de fuera de la imagen no influye)")

# 06: ejemplos, imágenes medias y componentes
pca_todas = PCA(n_components=8, random_state=SEMILLA).fit(recortes["B (nuestra)"])
varianza = pca_todas.explained_variance_ratio_
print(f"\nVarianza explicada por las primeras 8 componentes (todas las imágenes B): "
      + ", ".join(numero(100 * v, 1) + " %" for v in varianza)
      + f"  (total {numero(100 * varianza.sum(), 1)} %)")
media_ben = recortes["B (nuestra)"][y == 0].mean(axis=0).reshape(LADO_RECORTE, LADO_RECORTE)
media_mal = recortes["B (nuestra)"][y == 1].mean(axis=0).reshape(LADO_RECORTE, LADO_RECORTE)
fig, ejes = plt.subplots(3, 8, figsize=(19, 8))
rng_ejemplos = np.random.default_rng(SEMILLA)
for k, valor in enumerate([0, 1]):
    elegidas = rng_ejemplos.choice(np.where(y == valor)[0], 4, replace=False)
    for j, indice in enumerate(elegidas):
        eje = ejes[0, 4 * k + j]
        eje.imshow(recortes["B (nuestra)"][indice].reshape(LADO_RECORTE, LADO_RECORTE), cmap="gray")
        eje.set_title(f"{'benigna' if valor == 0 else 'maligna'}\n{datos.loc[indice, 'id']}", fontsize=9,
                      color=COLORES_CLASE["benign" if valor == 0 else "malignant"])
for eje, (imagen, nombre, mapa) in zip(ejes[1, :3], [(media_ben, "media benignas", "gray"),
                                                    (media_mal, "media malignas", "gray"),
                                                    (media_mal - media_ben, "maligna − benigna", "RdBu_r")]):
    limite = np.abs(imagen).max()
    eje.imshow(imagen, cmap=mapa, **({"vmin": -limite, "vmax": limite} if mapa == "RdBu_r" else {}))
    eje.set_title(nombre, fontsize=10)
for eje in ejes[1, 3:]:
    eje.set_visible(False)
for k, eje in enumerate(ejes[2]):
    componente = pca_todas.components_[k].reshape(LADO_RECORTE, LADO_RECORTE)
    limite = np.abs(componente).max()
    eje.imshow(componente, cmap="RdBu_r", vmin=-limite, vmax=limite)
    eje.set_title(f"componente {k + 1}\n({numero(100 * varianza[k], 1)} % de la varianza)", fontsize=9)
for eje in ejes.ravel():
    eje.set_xticks([])
    eje.set_yticks([])
plt.suptitle("PCA del aspecto de la lesión (recortes de 32 x 32, nuestra segmentación). Arriba: ejemplos. "
             "Medio: imagen media por clase y su diferencia. Abajo: primeras componentes")
plt.tight_layout()
guardar_figura("06_pca_componentes.png")

# 06b: curvas ROC con los tres conjuntos (B)
ESTILOS = {"descriptores": ":", "PCA": "--", "descriptores + PCA": "-"}
fig, ejes = plt.subplots(1, 2, figsize=(13, 6))
for eje, nombre_modelo in zip(ejes, MODELOS):
    for conjunto in CONJUNTOS:
        p = resultados_pca[(nombre_modelo, "B (nuestra)", conjunto)]["probabilidad"]
        fpr, tpr, _ = roc_curve(y, p)
        eje.plot(fpr, tpr, ESTILOS[conjunto], color=COLORES_MODELO[nombre_modelo], linewidth=2,
                 label=f"{conjunto}: AUC = {numero(roc_auc_score(y, p), 3)}")
    eje.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1)
    eje.set_xlabel("1 − especificidad (falsas alarmas)")
    eje.set_ylabel("Sensibilidad (malignas detectadas)")
    eje.set_title(f"{nombre_modelo}, B (nuestra)")
    eje.legend(loc="lower right")
    eje.spines[["top", "right"]].set_visible(False)
plt.suptitle("Curvas ROC con descriptores, con PCA del aspecto y con los dos (5 pliegues juntos)")
plt.tight_layout()
guardar_figura("06b_pca_roc.png")

# 06c: AUC de cada pliegue con cada conjunto
fig, ejes = plt.subplots(1, 4, figsize=(20, 5))
for eje, (nombre_modelo, nombre_tabla) in zip(ejes, resultados):
    matriz = np.array([resultados_pca[(nombre_modelo, nombre_tabla, c)]["auc"] for c in CONJUNTOS])
    for k in range(matriz.shape[1]):
        eje.plot(range(len(CONJUNTOS)), matriz[:, k], "-o", color="gray", alpha=0.45)
    eje.plot(range(len(CONJUNTOS)), matriz.mean(axis=1), "-s", color="black", linewidth=2.5,
             markersize=8, label="media")
    eje.set_xticks(range(len(CONJUNTOS)), CONJUNTOS, rotation=15)
    eje.set_title(f"{nombre_modelo}\n{nombre_tabla}", fontsize=10)
    eje.spines[["top", "right"]].set_visible(False)
ejes[0].set_ylabel("AUC del pliegue")
ejes[0].legend()
plt.suptitle("AUC de cada pliegue (gris) con descriptores, con PCA y con los dos")
plt.tight_layout()
guardar_figura("06c_pca_pliegues.png")

# 06d: qué guarda la PCA
X_rec = recortes["B (nuestra)"]
pca_completa = PCA(n_components=60, random_state=SEMILLA).fit(X_rec)
acumulada = np.cumsum(pca_completa.explained_variance_ratio_)
print(f"\nVarianza de los recortes que guardan {N_COMPONENTES} componentes: "
      f"{numero(100 * acumulada[N_COMPONENTES - 1], 1)} %")
ejemplos_rec = [np.where(y == 0)[0][0], np.where(y == 1)[0][0], np.where(y == 1)[0][5]]
fig = plt.figure(figsize=(17, 9))
eje = fig.add_subplot(1, 2, 1)
eje.plot(range(1, len(acumulada) + 1), 100 * acumulada, "-o", markersize=3, color="#2a78b5")
eje.axvline(N_COMPONENTES, color="tab:red", linestyle="--",
            label=f"{N_COMPONENTES} componentes: {numero(100 * acumulada[N_COMPONENTES - 1], 1)} %")
eje.set_xlabel("Cantidad de componentes")
eje.set_ylabel("% de la variación entre recortes que se conserva")
eje.set_title("Cuánto de los recortes guarda la PCA")
eje.legend()
eje.spines[["top", "right"]].set_visible(False)
columnas_rec = [("original", None), ("1 componente", 1), ("3 componentes", 3), (f"{N_COMPONENTES} componentes", N_COMPONENTES)]
for k, indice in enumerate(ejemplos_rec):
    coeficientes = pca_completa.transform(X_rec[indice:indice + 1])[0]
    for j, (nombre, n) in enumerate(columnas_rec):
        eje = fig.add_subplot(3, 8, 8 * k + 5 + j)
        if n is None:
            imagen = X_rec[indice]
        else:
            imagen = pca_completa.mean_ + coeficientes[:n] @ pca_completa.components_[:n]
        eje.imshow(imagen.reshape(LADO_RECORTE, LADO_RECORTE), cmap="gray")
        eje.set_xticks([])
        eje.set_yticks([])
        if k == 0:
            eje.set_title(nombre, fontsize=10)
        if j == 0:
            eje.set_ylabel(f"{datos.loc[indice, 'clase']}\n{datos.loc[indice, 'id'].split(' ')[-1]}", fontsize=9)
plt.suptitle(f"La PCA resume cada recorte de 1024 píxeles en {N_COMPONENTES} números: con ellos se reconstruye "
             "la forma general (lesión, borde, sombra) y se pierde sobre todo el grano del speckle")
plt.tight_layout()
guardar_figura("06d_pca_reconstruccion.png")

# Modelo final: la combinación con mayor AUC con nuestra segmentación
combinaciones_B = [(m, c) for m in MODELOS for c in CONJUNTOS]
modelo_final, conjunto_final = max(combinaciones_B,
                                   key=lambda mc: np.mean(resultados_pca[(mc[0], "B (nuestra)", mc[1])]["auc"]))
r_final = resultados_pca[(modelo_final, "B (nuestra)", conjunto_final)]
print(f"\nModelo final (mayor AUC con nuestra segmentación): {modelo_final} con {conjunto_final}")
print(f"  AUC = {media_desvio(r_final['auc'])}   IC 95 % {intervalo(auc_bootstrap(r_final['probabilidad']))}")
print(f"  Umbral 0,5:                    sensibilidad = {media_desvio(r_final['sens 0,5'])}   "
      f"especificidad = {media_desvio(r_final['espec 0,5'])}")
print(f"  Umbral de sensibilidad >= 0,9: sensibilidad = {media_desvio(r_final['sens 90'])}   "
      f"especificidad = {media_desvio(r_final['espec 90'])}")
ruta_probabilidades = os.path.join(CARPETA_SALIDA, "probabilidades_modelo_final.csv")
pd.DataFrame({"id": datos["id"], "clase": datos["clase"], "probabilidad maligna": r_final["probabilidad"],
              "dice maligna (sens 0,9)": r_final["prediccion 90"]}).to_csv(ruta_probabilidades, index=False)
print(f"  Probabilidades guardadas en {ruta_probabilidades}")

# 06e: de qué depende el modelo final (importancia por permutación sobre las
# variables que recibe el clasificador: 5 descriptores + cada componente).
# En cada pliegue: PCA con entrenamiento, modelo con entrenamiento, y en la
# prueba se mezcla cada variable y se mide cuánto baja el AUC. (El orden de
# las componentes puede variar un poco entre pliegues; es una aproximación.)
usa_descriptores = conjunto_final != "PCA"
X_desc_B = B[DESCRIPTORES].to_numpy()
nombres_variables = (DESCRIPTORES if usa_descriptores else []) + [f"comp. {k + 1}" for k in range(N_COMPONENTES)]
importancias = []
for i_ent, i_pru in pliegues:
    pca = PCA(n_components=N_COMPONENTES, random_state=SEMILLA).fit(X_rec[i_ent])
    Z_ent, Z_pru = pca.transform(X_rec[i_ent]), pca.transform(X_rec[i_pru])
    if usa_descriptores:
        Z_ent, Z_pru = np.column_stack([X_desc_B[i_ent], Z_ent]), np.column_stack([X_desc_B[i_pru], Z_pru])
    modelo = MODELOS[modelo_final]().fit(Z_ent, y[i_ent])
    perm = permutation_importance(modelo, Z_pru, y[i_pru], scoring="roc_auc", n_repeats=20, random_state=SEMILLA)
    importancias.append(perm.importances_mean)
importancias = np.array(importancias)
print(f"\nImportancia por permutación en el modelo final (caída del AUC al mezclar la variable):")
orden_imp = np.argsort(-importancias.mean(axis=0))
for k in orden_imp:
    print(f"  {nombres_variables[k]:16s} {media_desvio(importancias[:, k], 3)}")

pca_figura = PCA(n_components=N_COMPONENTES, random_state=SEMILLA).fit(X_rec)
componentes_top = [k - (len(DESCRIPTORES) if usa_descriptores else 0) for k in orden_imp
                   if nombres_variables[k].startswith("comp.")][:4]
fig = plt.figure(figsize=(17, 6.5))
eje = fig.add_subplot(1, 2, 1)
colores_barras = ["#c8553d" if n in DESCRIPTORES else "#7b5ea7" for n in nombres_variables]
eje.barh(range(len(nombres_variables)), importancias.mean(axis=0), xerr=importancias.std(axis=0),
         color=colores_barras, capsize=3)
eje.set_yticks(range(len(nombres_variables)), nombres_variables)
eje.invert_yaxis()
eje.axvline(0, color="black", linewidth=1)
eje.set_xlabel("Caída del AUC al mezclar la variable")
eje.set_title(f"{modelo_final}, {conjunto_final}, B (rojo = descriptor, violeta = componente PCA)")
eje.spines[["top", "right"]].set_visible(False)
for j, k in enumerate(componentes_top):
    eje = fig.add_subplot(2, 4, 3 + (j // 2) * 4 + (j % 2))
    componente = pca_figura.components_[k].reshape(LADO_RECORTE, LADO_RECORTE)
    limite = np.abs(componente).max()
    eje.imshow(componente, cmap="RdBu_r", vmin=-limite, vmax=limite)
    eje.set_title(f"componente {k + 1}", fontsize=10)
    eje.set_xticks([])
    eje.set_yticks([])
plt.suptitle("De qué depende el modelo final, y cómo se ven las 4 componentes que más usa "
             "(rojo/azul: zonas que suben/bajan juntas)")
plt.tight_layout()
guardar_figura("06e_importancia_final.png")

# 06f: resumen de todas las combinaciones (B) y matriz de confusión del modelo final
fig, ejes = plt.subplots(1, 2, figsize=(16, 5.5), gridspec_kw={"width_ratios": [2.2, 1]})
eje = ejes[0]
etiquetas, medias, bajos, altos, colores = [], [], [], [], []
for nombre_modelo, conjunto in combinaciones_B:
    p = resultados_pca[(nombre_modelo, "B (nuestra)", conjunto)]["probabilidad"]
    valores = auc_bootstrap(p)
    auc = roc_auc_score(y, p)
    etiquetas.append(f"{nombre_modelo}\n{conjunto}")
    medias.append(auc)
    bajos.append(auc - np.percentile(valores, 2.5))
    altos.append(np.percentile(valores, 97.5) - auc)
    colores.append(COLORES_MODELO[nombre_modelo])
posiciones = np.arange(len(etiquetas))
eje.barh(posiciones, medias, xerr=[bajos, altos], color=colores, alpha=0.85, capsize=4)
for k, (nombre_modelo, conjunto) in enumerate(combinaciones_B):
    eje.text(medias[k] + altos[k] + 0.005, k, numero(medias[k], 3)
             + ("  <- modelo final" if (nombre_modelo, conjunto) == (modelo_final, conjunto_final) else ""),
             va="center", fontsize=10, fontweight="bold" if (nombre_modelo, conjunto) == (modelo_final, conjunto_final) else None)
eje.set_yticks(posiciones, etiquetas, fontsize=9)
eje.invert_yaxis()
eje.set_xlim(0.6, 1)
eje.set_xlabel("AUC con nuestra segmentación (5 pliegues juntos; barra = IC 95 % bootstrap)")
eje.set_title("Todas las combinaciones de modelo y variables")
eje.spines[["top", "right"]].set_visible(False)
eje = ejes[1]
pred = r_final["prediccion 90"]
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
eje.set_title(f"Modelo final con umbral de sensibilidad >= 0,9\n({modelo_final}, {conjunto_final})", fontsize=10)
plt.tight_layout()
guardar_figura("06f_resumen_modelos.png")


# ---------------------------------------------------------------------------
# BLOQUE 7. Sesgo de las máscaras manuales.
# Si quien dibujó las máscaras trazó las benignas como óvalos lisos y las
# malignas con más detalle, los descriptores de forma de A estarían midiendo en
# parte el dibujo y no la lesión. Dos medidas de la máscara (la mancha del clic):
#   - IoU con su elipse equivalente: cerca de 1 = casi una elipse.
#   - Solidez = área de la máscara ÷ área de su envolvente convexa (la menor
#     figura convexa que la contiene). 1 = convexa, sin entrantes; menor = con
#     entrantes o bordes irregulares.
# Para cada medida: comparación benignas vs malignas (Mann-Whitney, dos colas)
# y AUC de la medida SOLA para separar las clases. Si una sola medida del
# dibujo separa casi perfecto (AUC cerca de 1), la máscara manual "trae" el
# diagnóstico. Como control, la solidez de NUESTRA segmentación: si con
# nuestra máscara separa mucho menos, la diferencia está en el dibujo.
# AUC: se informa hacia el lado en que separa (si es más baja en malignas,
# 1 − AUC).
# Figura (07): las tres medidas por clase.
# ---------------------------------------------------------------------------
titulo("BLOQUE 7. Sesgo de las máscaras: IoU con la elipse y solidez")

es_maligna = (df["clase"] == "malignant").to_numpy()
MEDIDAS_SESGO = [("iou elipse", "IoU con la elipse, máscara manual"),
                 ("solidez manual", "Solidez, máscara manual"),
                 ("solidez nuestra", "Solidez, nuestra segmentación")]
print("Test: Mann-Whitney U (dos colas). AUC de la medida sola para separar benignas de malignas.")
for columna, nombre in MEDIDAS_SESGO:
    validas = df[columna].notna().to_numpy()
    valores = df[columna].to_numpy()
    benignas, malignas = valores[validas & ~es_maligna], valores[validas & es_maligna]
    _, p = mannwhitneyu(benignas, malignas)
    auc = roc_auc_score(es_maligna[validas], valores[validas])
    lado = "más alta en malignas" if auc >= 0.5 else "más baja en malignas"
    print(f"  {nombre}:")
    print(f"     benignas mediana = {numero(np.median(benignas), 3)} (n = {len(benignas)})   "
          f"malignas mediana = {numero(np.median(malignas), 3)} (n = {len(malignas)})   {formato_p(p)}")
    print(f"     AUC de esta medida sola = {numero(max(auc, 1 - auc), 3)} ({lado})")

rng_puntos = np.random.default_rng(0)
fig, ejes = plt.subplots(1, len(MEDIDAS_SESGO), figsize=(16, 5.2))
for eje, (columna, nombre) in zip(ejes, MEDIDAS_SESGO):
    valores = [df.loc[(df["clase"] == c) & df[columna].notna(), columna].to_numpy() for c in ["benign", "malignant"]]
    eje.boxplot(valores, widths=0.5, showfliers=False, medianprops={"color": "black", "linewidth": 2})
    for k, (clase, v) in enumerate(zip(["benign", "malignant"], valores), start=1):
        eje.scatter(k + rng_puntos.uniform(-0.18, 0.18, len(v)), v, s=8, alpha=0.45,
                    color=COLORES_CLASE[clase], edgecolors="none")
    validas = df[columna].notna().to_numpy()
    auc = roc_auc_score(es_maligna[validas], df.loc[validas, columna])
    eje.set_xticks([1, 2], [f"benign\n(n = {len(valores[0])})", f"malignant\n(n = {len(valores[1])})"])
    eje.set_title(f"{nombre}\nAUC sola = {numero(max(auc, 1 - auc), 3)}", fontsize=11)
    eje.spines[["top", "right"]].set_visible(False)
ejes[0].set_ylabel("Valor de la medida")
plt.suptitle("Sesgo de las máscaras manuales: las benignas están dibujadas casi elípticas y convexas "
             "(con nuestra segmentación la misma medida separa mucho menos)")
plt.tight_layout()
guardar_figura("07_sesgo_mascaras.png")