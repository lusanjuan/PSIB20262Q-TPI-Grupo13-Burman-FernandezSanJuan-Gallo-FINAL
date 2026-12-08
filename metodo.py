# metodo.py
# El método completo aplicado a UNA imagen, para la interfaz (interfaz.py).
# Usa exactamente las mismas funciones que los pasos 2 a 6:
#   paso 2: detectar_marcas y rellenar (marcas.py)
#   pasos 3 y 4: filtro de Lee con la varianza del ruido del paso 3 (filtros.py)
#   paso 5: unión de region growing y Random Walker desde el clic (segmentacion.py),
#           con los parámetros elegidos
#   paso 6: el modelo final del paso 6: Random Forest con los 5 descriptores
#           (descriptores.py) y 10 componentes PCA del recorte de la lesión
# El clasificador se entrena con lo que guardó el paso 6, calculado con nuestra
# segmentación (como en un uso real): los descriptores "B" (descriptores.csv)
# y los recortes de 32 x 32 (recortes_B.npz).

import os
import warnings

import numpy as np
import pandas as pd
from scipy import ndimage
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from marcas import detectar_marcas, rellenar
from filtros import filtro_lee, ruido_para_lee, peso_lee, abanico
from segmentacion import segmentar, segmentar_union, ventana_alrededor
from descriptores import descriptores, mancha_del_clic, recorte_lesion, LADO_RECORTE

# Método y parámetros de la segmentación: los que eligió el paso 5 (los lee de
# outputs/paso5_segmentacion/parametros_elegidos.csv, así siempre coinciden con
# las segmentaciones con las que el paso 6 entrenó el clasificador).
RUTA_PARAMETROS = "outputs/paso5_segmentacion/parametros_elegidos.csv"
if not os.path.exists(RUTA_PARAMETROS):
    raise FileNotFoundError(f"No existe {RUTA_PARAMETROS}. En tu compu: corré el paso 5. En la versión "
                            "publicada: subí ese archivo a GitHub con git add -f.")
_parametros = pd.read_csv(RUTA_PARAMETROS).set_index("metodo")
# Método final: "Unión" (region growing ∪ Random Walker) o uno solo de los dos.
METODO = str(_parametros["final"].iloc[0]) if "final" in _parametros.columns else str(_parametros.index[0])
# Region growing: su ventana y su tolerancia son las que se pueden cambiar en la interfaz
LADO = int(_parametros.loc["Region growing", "ventana"])
TOLERANCIA = float(_parametros.loc["Region growing", "parametro"])
# Random Walker: fijo, con los parámetros del paso 5
if "Random Walker" in _parametros.index:
    LADO_RW = int(_parametros.loc["Random Walker", "ventana"])
    BETA = float(_parametros.loc["Random Walker", "parametro"])

# Umbral de la interfaz: probabilidad >= 0,5 -> maligna. El Random Forest se
# entrena con class_weight="balanced" (benignas y malignas pesan lo mismo), así
# que 0,5 queda cerca del equilibrio entre sensibilidad y especificidad.
# (El umbral de sensibilidad >= 0,9 del paso 6 marca como malignas a casi la
# mitad de las imágenes: sirve para el análisis, no para mostrar un resultado.)
UMBRAL = 0.5

DESCRIPTORES = ["circularidad", "alto/ancho", "ecogenicidad", "sombra", "homogeneidad"]
N_COMPONENTES = 10
COMPONENTES = [f"componente {i}" for i in range(1, N_COMPONENTES + 1)]
RUTA_DESCRIPTORES = "outputs/paso6_clasificador/descriptores.csv"
RUTA_RECORTES = "outputs/paso6_clasificador/recortes_B.npz"
SEMILLA = 13


def clasificador():
    """El modelo final del paso 6 (mismos parámetros): recibe
    [5 descriptores | 1024 píxeles del recorte]; los descriptores pasan tal cual
    y los píxeles se resumen con una PCA de 10 componentes, ajustada solo con
    los datos de entrenamiento. Después, Random Forest de 500 árboles con al
    menos 5 lesiones por hoja y class_weight "balanced"."""
    n = len(DESCRIPTORES)
    columnas = ColumnTransformer([
        ("descriptores", "passthrough", list(range(n))),
        ("pca", PCA(n_components=N_COMPONENTES, random_state=SEMILLA), list(range(n, n + LADO_RECORTE ** 2))),
    ])
    bosque = RandomForestClassifier(n_estimators=500, min_samples_leaf=5, class_weight="balanced",
                                    random_state=SEMILLA, n_jobs=-1)
    return make_pipeline(columnas, bosque)


def entrenar():
    """Entrena el clasificador con lo que guardó el paso 6 y estima cómo anda.
    - Validación cruzada agrupada de 5 pliegues, con los mismos grupos de
      duplicados y la misma semilla que el paso 6: cada imagen recibe la
      probabilidad de un modelo que no la vio. Con esas probabilidades se
      calcula el AUC (media de los pliegues, como en el informe), y la
      sensibilidad y la especificidad con el umbral UMBRAL.
    - El modelo final se entrena con todas las imágenes.
    Devuelve un diccionario con el modelo, el umbral, las métricas, las
    medianas de cada variable por clase y en total (para comparar y explicar
    en la interfaz)."""
    for ruta in [RUTA_DESCRIPTORES, RUTA_RECORTES]:
        if not os.path.exists(ruta):
            raise FileNotFoundError(f"No existe {ruta}. En tu compu: corré los pasos 1 a 6. En la versión "
                                    "publicada: subí ese archivo a GitHub con git add -f.")
    tabla = pd.read_csv(RUTA_DESCRIPTORES)
    guardados = np.load(RUTA_RECORTES, allow_pickle=True)
    recortes = pd.DataFrame(guardados["recortes"], index=guardados["ids"])
    columnas = ["B " + d for d in DESCRIPTORES]
    tabla = tabla.dropna(subset=columnas)
    tabla = tabla[tabla["id"].isin(recortes.index)].reset_index(drop=True)
    X = np.hstack([tabla[columnas].to_numpy(), recortes.loc[tabla["id"]].to_numpy()])
    y = (tabla["clase"] == "malignant").astype(int).to_numpy()
    grupos = tabla["grupo"].to_numpy()

    probabilidad = np.zeros(len(y))
    auc_pliegues = []
    validacion = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
    for i_ent, i_pru in validacion.split(X, y, groups=grupos):
        probabilidad[i_pru] = clasificador().fit(X[i_ent], y[i_ent]).predict_proba(X[i_pru])[:, 1]
        auc_pliegues.append(roc_auc_score(y[i_pru], probabilidad[i_pru]))
    prediccion = probabilidad >= UMBRAL

    modelo = clasificador().fit(X, y)
    variables = modelo[:-1].transform(X)          # 5 descriptores + 10 componentes de cada imagen
    nombres = DESCRIPTORES + COMPONENTES
    referencia = {clase: {d: float(np.median(variables[y == k, j])) for j, d in enumerate(nombres)}
                  for clase, k in [("benign", 0), ("malignant", 1)]}
    return {
        "modelo": modelo,
        "umbral": float(UMBRAL),
        "metricas": {
            "lesiones": len(y),
            "auc": float(np.mean(auc_pliegues)),
            "sensibilidad": (prediccion & (y == 1)).sum() / (y == 1).sum(),
            "especificidad": (~prediccion & (y == 0)).sum() / (y == 0).sum(),
        },
        "referencia": referencia,
        "medianas": np.median(variables, axis=0),  # para explicar cada predicción (ver analizar)
        "varianza_pca": float(modelo[0].named_transformers_["pca"].explained_variance_ratio_.sum()),
    }


def semilla_desde_mascara(mascara):
    """El punto más adentro de la máscara (el mismo clic simulado del paso 5)."""
    return np.unravel_index(np.argmax(ndimage.distance_transform_edt(mascara)), mascara.shape)


def referencia_manual(mascara, semilla):
    """La lesión manual que contiene el clic; si el clic cae afuera, la más grande."""
    etiquetas, n = ndimage.label(mascara)
    if n == 0:
        return mascara
    if etiquetas[semilla] > 0:
        return etiquetas == etiquetas[semilla]
    tamanios = np.bincount(etiquetas.ravel())[1:]
    return etiquetas == (np.argmax(tamanios) + 1)


def dice(a, b):
    """Dice = 2·|A∩B| / (|A| + |B|). 1 = coinciden exacto, 0 = no se tocan."""
    total = a.sum() + b.sum()
    return 1.0 if total == 0 else 2 * (a & b).sum() / total


def analizar(img, semilla, lado, entrenado, tolerancia=None):
    """Corre el método completo sobre una imagen en gris (0-255), un clic
    (fila, columna), una ventana de `lado` px y una tolerancia del region growing
    (si no se indica, la que eligió el paso 5). Devuelve un diccionario con
    todos los pasos intermedios y el resultado."""
    tolerancia = TOLERANCIA if tolerancia is None else tolerancia
    img = np.asarray(img, dtype=np.uint8)
    semilla = tuple(int(v) for v in semilla)

    # Paso 2: marcas
    marcas = detectar_marcas(img)
    limpia = rellenar(img, marcas)

    # Pasos 3 y 4: Lee
    var_ruido = ruido_para_lee(limpia, marcas)
    con_lee = filtro_lee(limpia, var_ruido)

    # Paso 5: segmentación desde el clic. La ventana que se devuelve es la de
    # region growing (la que se puede cambiar en la interfaz).
    ventana = ventana_alrededor(img.shape, semilla, lado)
    if METODO == "Unión":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")     # aviso de rango de Random Walker con beta alto
            completa, _, _ = segmentar_union(con_lee, semilla, lado, tolerancia, LADO_RW, BETA)
    else:
        clic_ventana = (semilla[0] - ventana[0].start, semilla[1] - ventana[1].start)
        completa = np.zeros(img.shape, dtype=bool)
        completa[ventana] = segmentar(METODO, con_lee[ventana], clic_ventana, tolerancia)
    mascara = mancha_del_clic(completa, semilla)

    resultado = {
        "marcas": marcas, "imagen_limpia": limpia, "con_lee": con_lee,
        "peso_k": peso_lee(limpia, var_ruido), "var_ruido": var_ruido,
        "mascara": mascara, "ventana": ventana,
        "clase": None, "probabilidad_maligna": None, "descriptores": None, "error": None,
        "aportes": None, "tolerancia": tolerancia,
    }
    if not mascara.any():
        resultado["error"] = "No se pudo segmentar desde ese punto. Probá con un clic más adentro de la lesión."
        return resultado

    # Paso 6: descriptores y clasificación (sobre la imagen limpia sin filtrar, como en el paso 6)
    valores = descriptores(limpia, mascara)
    if any(not np.isfinite(valores[d]) for d in DESCRIPTORES):
        resultado["error"] = ("No se pudo calcular algún descriptor (por ejemplo, la sombra posterior cae "
                              "fuera de la imagen). Probá con otra imagen o con otro clic.")
        return resultado
    recorte = recorte_lesion(limpia, mascara, abanico(limpia))
    x = np.concatenate([[valores[d] for d in DESCRIPTORES], recorte])[None, :]
    modelo = entrenado["modelo"]
    probabilidad = float(modelo.predict_proba(x)[0, 1])
    resultado["descriptores"] = {d: float(valores[d]) for d in DESCRIPTORES}

    # Variables que ve el Random Forest: los 5 descriptores y las 10 componentes
    # (los coeficientes de esta lesión en cada patrón de la PCA).
    variables = modelo[:-1].transform(x)[0]
    resultado["componentes"] = variables[len(DESCRIPTORES):]
    pca = modelo[0].named_transformers_["pca"]
    resultado["recorte"] = recorte.reshape(LADO_RECORTE, LADO_RECORTE)
    resultado["reconstruccion"] = pca.inverse_transform(resultado["componentes"][None, :])[0].reshape(
        LADO_RECORTE, LADO_RECORTE)

    # Aporte de cada variable a ESTA predicción. Un Random Forest no tiene
    # coeficientes, así que se pregunta: ¿cuánto cambiaría la probabilidad si
    # esta lesión tuviera un valor típico (la mediana de todas las lesiones) en
    # esa variable?  aporte = p(lesión) − p(lesión con esa variable en la mediana)
    # (+ empuja hacia maligna, − hacia benigna). Las 10 componentes se tratan
    # juntas, como "aspecto de la lesión".
    bosque, medianas = modelo[-1], entrenado["medianas"]

    def sin(indices):
        z = variables.copy()
        z[indices] = medianas[indices]
        return float(bosque.predict_proba(z[None, :])[0, 1])

    aportes = {d: probabilidad - sin([j]) for j, d in enumerate(DESCRIPTORES)}
    aportes["aspecto (PCA)"] = probabilidad - sin(list(range(len(DESCRIPTORES), len(variables))))
    resultado["aportes"] = aportes
    resultado["probabilidad_tipica"] = sin(list(range(len(variables))))
    resultado["probabilidad_maligna"] = probabilidad
    resultado["clase"] = "maligna" if probabilidad >= entrenado["umbral"] else "benigna"
    return resultado