# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
# ---

# %% [markdown]
# # 06 · Set fijo de variables, ensamble y tuning
#
# **Objetivo.** Juntar lo aprendido en las ramas `feature/gustavo-ingenieria-variables`,
# `feature/eda_JAE`, `feature/estructura-experimentos` y `feature/features-woe` para:
#
# 1. Fijar **un solo conjunto de variables** con el que el equipo siga trabajando.
# 2. Validar la hipótesis pendiente del EDA: `NumberOfOpenCreditLinesAndLoans` y
#    `NumberRealEstateLoansOrLines` tienen señal real pero no lineal (forma de "U").
# 3. Proponer un **ensamble** de modelos distintos, ajustar sus hiperparámetros y medir si
#    mejora a lo mejor que ya se tiene (`lightgbm_tuned`, CV 0.86654, Kaggle 0.87947).
#
# Todo con un protocolo pensado para **no sobreajustar**: el leaderboard público usa solo el
# 30% de `test` y el privado el 100%, así que una mejora que solo se ve en el público no sirve.

# %% [markdown]
# ## 0. Punto de partida: lo que ya se sabe
#
# | Rama | Experimento | Variables | Modelo | CV AUC | Kaggle público |
# |---|---|---|---|---|---|
# | estructura-experimentos | `baseline_lightgbm` | `prepare()` 28 | LightGBM por defecto | 0.86355 | 0.87884 |
# | features-woe | `logreg_woe_ext` | 28 + WOE (líneas, inmuebles, edad, utilización) | Logística | 0.85882 | 0.87089 |
# | features-woe | `ensemble_lgbm_logreg_w07` | 29 \| + WOE | Voting 0.7 / 0.3 | 0.86481 | 0.87898 |
# | features-woe | **`lightgbm_tuned`** | `prepare()` 29 (+ `no_credit_lines`) | LightGBM afinado, lr 0.02, 555 árboles | **0.86654** | **0.87947** |
# | features-woe | `ensemble_tuned_logreg_w09` | 29 \| + WOE | Voting 0.9 / 0.1 | 0.86658 | — |
# | eda_JAE | `jae_2b_xgboost_ajustado` | `engineering_jae` 23 | XGBoost depth 6, ~158 árboles | 0.86586 | **0.87992** |
# | eda_JAE | `jae_4_xgboost_fe_semillas` | `prepare()` 28 | XGBoost 2b, lr 0.01, 5 semillas | 0.86663 | — |
# | eda_JAE | `jae_5_entrega_b_mezcla` | JAE + FE | mezcla 50/50 de XGBoost | 0.86663 | — |
# | gustavo | set mínimo vs base | 16 vs 28 | XGBoost depth 4 | 0.86529 vs 0.86529 (5×3, semilla 7) | — |
#
# CV AUC en la partición estándar del equipo (`get_cv()`, semilla 985), salvo donde se indica.
#
# **Aprendizajes que se usan aquí:**
# - **Variables:** las familias nuevas de Gustavo (cohorte por edad, picos, exposición,
#   frecuencia de ingreso, riesgo por segmento) no aportan. Con XGBoost el set mínimo de 16
#   columnas empata con el de 28. JAE encontró que `prepare()` le gana a `engineering_jae` con el
#   mismo XGBoost (+0.00025).
# - **Modelo:** árboles chicos y regularizados (profundidad 3–4, `num_leaves` ~14, hojas con muchas
#   observaciones) es lo que mejor funciona. Entrenar con todo el fold con número fijo de árboles
#   ayudó más que promediar semillas.
# - **Ensamble:** la logística con WOE ayudaba al LightGBM *por defecto* (lo suavizaba), pero ya no
#   aporta al LightGBM afinado. Mezclar dos XGBoost casi idénticos (Spearman 0.998) no aporta.
#   Para ganar con un ensamble hacen falta **modelos realmente distintos**.
# - **Leaderboard:** `jae_2b` tiene *menor* CV que `lightgbm_tuned` (0.86586 vs 0.86654) y *mayor*
#   score público (0.87992 vs 0.87947). Con ~13,500 filas en el público, diferencias de 0.0005 son
#   ruido (se cuantifica en la sección 7).

# %% [markdown]
# ## 1. Protocolo contra el sobreajuste
#
# Se usan **tres particiones distintas** de `train`, cada una con un solo papel. Ninguna decisión se
# mide en la misma partición donde se tomó:
#
# | Partición | Esquema | Papel |
# |---|---|---|
# | **selección** | 5 folds × 2 repeticiones, semilla 7 | Elegir variables, comparar modelos y elegir los pesos del ensamble |
# | **búsqueda** | 5 folds, semilla 42 (`get_cv(random_state=42)`) | Búsqueda de hiperparámetros (como recomienda el README) |
# | **estándar** | 5 folds, semilla 985 (`get_cv()`) | Solo confirmación final y registro en la bitácora: comparable con todo lo anterior |
#
# **Criterios de decisión:**
# - Toda comparación es **pareada** (mismos folds): Δ = AUC(candidato) − AUC(referencia) fold por
#   fold, con su error estándar (EE).
# - Un cambio se acepta solo si **Δ > 2·EE** y mejora en la mayoría de los folds. Si no, se queda
#   la opción más simple (menos variables, menos modelos, modelo más regularizado).
# - En el tuning se usa la **regla de 1 EE pareado**: entre las configuraciones cuya diferencia
#   fold por fold con la mejor está a menos de 1 EE, se elige la más regularizada. Así se evita
#   quedarse con la que ganó por azar. (El EE tiene que ser *pareado*: ver la nota de la sección 4.1.)
# - El leaderboard público **no se usa para decidir**: solo se anota.

# %%
import json
import sys
import time
import warnings
from itertools import combinations, product
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from lightgbm import LGBMClassifier
from scipy.stats import rankdata
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
from evaluation import N_SPLITS, get_cv, log_experiment, read_log
from features.features import ID, TARGET, UTIL, clean, prepare
from features.woe import OPEN_LINES, RE_LOANS, U_BINS, WOEEncoder
from inference import make_submission

warnings.filterwarnings("ignore", category=UserWarning)
pd.set_option("display.width", 160)
SEED, N_JOBS = 985, 8
T0 = time.perf_counter()

train = pd.read_csv(ROOT / "data/raw/train.csv")
test = pd.read_csv(ROOT / "data/raw/test.csv")
sample = pd.read_csv(ROOT / "data/raw/sample_submission.csv")
y = train[TARGET].astype(int)
X = prepare(train)  # set candidato: prepare() con no_credit_lines (29 columnas)
X_test = prepare(test)
assert list(X.columns) == list(X_test.columns)
print("train:", X.shape, "| test:", X_test.shape, "| tasa de impago:", round(y.mean(), 4))

# %%
SPLITS_SEL = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=7).split(X, y))
SPLITS_SEARCH = list(get_cv(random_state=42).split(X, y))
SPLITS_STD = list(get_cv().split(X, y))


def cv_oof(model, X, splits):
    """Ajusta `model` en cada fold. Devuelve (AUC por fold, predicción OOF por repetición)."""
    n_rep = len(splits) // N_SPLITS
    oof = np.zeros((n_rep, len(X)))
    aucs = np.zeros(len(splits))
    for i, (tr, va) in enumerate(splits):
        est = clone(model).fit(X.iloc[tr], y.iloc[tr])
        p = est.predict_proba(X.iloc[va])[:, 1]
        oof[i // N_SPLITS, va] = p
        aucs[i] = roc_auc_score(y.iloc[va], p)
    return aucs, oof


def fold_aucs(model, X, splits):
    return cv_oof(model, X, splits)[0]


def aucs_from_oof(oof, splits):
    """AUC por fold de una predicción OOF ya calculada (p. ej. una mezcla de modelos)."""
    return np.array([roc_auc_score(y.iloc[va], oof[i // N_SPLITS, va])
                     for i, (_, va) in enumerate(splits)])


def pareada(cands: dict, ref: np.ndarray) -> pd.DataFrame:
    """Comparación fold por fold contra `ref`: Δ medio, error estándar y folds que mejoran."""
    rows = {}
    for k, a in cands.items():
        d = a - ref
        ee = d.std(ddof=1) / np.sqrt(len(d))
        rows[k] = {"auc": a.mean(), "delta": d.mean(), "error_est": ee,
                   "delta/EE": d.mean() / ee if ee > 0 else np.nan,
                   "folds_mejores": f"{int((d > 0).sum())}/{len(d)}"}
    return pd.DataFrame(rows).T.astype({"auc": float, "delta": float, "error_est": float,
                                        "delta/EE": float}).round(5)


def tiempo(seccion):
    print(f"[{seccion}] {(time.perf_counter() - T0) / 60:.1f} min acumulados")


# Referencia: LightGBM afinado de features-woe (`lightgbm_tuned`). Parámetros de la bitácora
# (redondeados a 4 decimales, así que el AUC puede diferir en el quinto decimal).
LGB_REF = dict(colsample_bytree=0.5066, min_child_samples=421, min_split_gain=0.4528,
               num_leaves=14, reg_alpha=7.1639, reg_lambda=0.5382, subsample=0.8212,
               subsample_freq=1, learning_rate=0.02, n_estimators=555,
               random_state=SEED, verbose=-1, n_jobs=N_JOBS)
# XGBoost 2b de JAE (lr 0.05, ~158 árboles por early stopping)
XGB_2B = dict(max_depth=6, min_child_weight=10, subsample=0.6, colsample_bytree=0.7,
              reg_lambda=10.0, gamma=0.5, learning_rate=0.05, n_estimators=160,
              tree_method="hist", random_state=SEED, n_jobs=N_JOBS)
lgb_ref, xgb_2b = LGBMClassifier(**LGB_REF), XGBClassifier(**XGB_2B)

# %% [markdown]
# ## 2. ¿Tienen señal `NumberOfOpenCreditLinesAndLoans` y `NumberRealEstateLoansOrLines`?
#
# ### 2.1 Tasa de impago por valor
# El EDA (`01_eda_karla`) mostró correlación casi nula (−0.04) pero una forma de "U". Se repite la
# tabla con más detalle, incluida `non_re_lines` (líneas que no son inmuebles), que hereda la U.

# %%
def tasa_por_bin(col, bins):
    g = y.groupby(pd.cut(X[col], bins), observed=True)
    return pd.DataFrame({"n": g.size(), "tasa_impago": g.mean().round(4)})


BINS_OL = [-1, 0, 1, 2, 3, 4, 5, 7, 9, 12, 15, 19, 25, 100]
BINS_RE = [-1, 0, 1, 2, 3, 4, 6, 100]
BINS_NONRE = [-100, 0, 1, 2, 4, 7, 10, 15, 100]
tablas = {OPEN_LINES: tasa_por_bin(OPEN_LINES, BINS_OL),
          RE_LOANS: tasa_por_bin(RE_LOANS, BINS_RE),
          "non_re_lines": tasa_por_bin("non_re_lines", BINS_NONRE)}

fig, axes = plt.subplots(1, 3, figsize=(16, 4))
for ax, (col, t) in zip(axes, tablas.items()):
    ax.plot(range(len(t)), t["tasa_impago"], marker="o")
    ax.axhline(y.mean(), ls="--", c="gray", lw=1, label=f"tasa global {y.mean():.3f}")
    ax.set_xticks(range(len(t)), [str(i) for i in t.index], rotation=45, ha="right")
    ax.set_title(col, fontsize=10)
    ax.set_ylabel("tasa de impago")
    ax.legend(fontsize=8)
plt.tight_layout()
plt.show()
for col, t in tablas.items():
    print(col)
    display(t.T)

# %% [markdown]
# **Lectura:** las tres son claramente no monótonas.
# - **Líneas abiertas:** 0 líneas → 25.6% de impago (casi 4 veces la tasa global), mínimo ~5.4% con
#   6–9 líneas y repunte suave hasta 8% con más de 25.
# - **Inmuebles:** 0 → 8.4%, mínimo 5.2% con 1, y sube fuerte con 5 o más (14%–20%).
# - Una correlación lineal (o un coeficiente de regresión logística sobre la variable cruda) no puede
#   representar esto: por eso parecían "variables débiles".

# %% [markdown]
# ### 2.2 ¿El modelo de árboles las usa? Prueba de quitar las columnas
# Se quita el bloque de estructura de crédito (las dos variables y sus derivadas
# `non_re_lines`, `no_credit_lines`) y se mide la pérdida de AUC con el LightGBM de referencia.

# %%
BLOQUE_CREDITO = [OPEN_LINES, RE_LOANS, "non_re_lines", "no_credit_lines"]
auc_sel = {"set_29": fold_aucs(lgb_ref, X, SPLITS_SEL)}
auc_sel["sin bloque de crédito"] = fold_aucs(lgb_ref, X.drop(columns=BLOQUE_CREDITO), SPLITS_SEL)
auc_sel["sin inmuebles"] = fold_aucs(lgb_ref, X.drop(columns=[RE_LOANS, "non_re_lines"]),
                                     SPLITS_SEL)
display(pareada({k: v for k, v in auc_sel.items() if k != "set_29"}, auc_sel["set_29"]))
tiempo("2.2")

# %% [markdown]
# ### 2.3 ¿Qué forma aprende el modelo? Contribuciones SHAP
# LightGBM calcula los valores SHAP de forma nativa (`pred_contrib=True`). Se ajusta en el train de
# un fold y se calculan en su validación (fuera de muestra). Se grafica la contribución media al
# log-odds según el valor de cada variable.

# %%
tr, va = SPLITS_SEL[0]
m = clone(lgb_ref).fit(X.iloc[tr], y.iloc[tr])
shap = pd.DataFrame(m.predict(X.iloc[va], pred_contrib=True)[:, :-1], columns=X.columns,
                    index=X.index[va])
shap["bloque_lineas"] = shap[[OPEN_LINES, "non_re_lines", "no_credit_lines"]].sum(axis=1)

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for ax, (col, bins, shap_col) in zip(axes, [(OPEN_LINES, BINS_OL, "bloque_lineas"),
                                             (RE_LOANS, BINS_RE, RE_LOANS)]):
    g = shap[shap_col].groupby(pd.cut(X.loc[shap.index, col], bins), observed=True).mean()
    ax.plot(range(len(g)), g.values, marker="o")
    ax.axhline(0, c="gray", lw=1)
    ax.set_xticks(range(len(g)), [str(i) for i in g.index], rotation=45, ha="right")
    ax.set_title(f"SHAP medio ({shap_col}) según {col}", fontsize=10)
    ax.set_ylabel("contribución al log-odds")
plt.tight_layout()
plt.show()
imp = shap.drop(columns="bloque_lineas").abs().mean().sort_values(ascending=False)
print("Importancia SHAP media |φ| (top 12):")
display(imp.head(12).round(4).to_frame("shap_abs_medio").T)

# %% [markdown]
# ### 2.4 ¿Ayudan transformaciones explícitas de estas variables?
# Si el árbol ya captura la U, transformarla a mano no debería aportar. Se prueban sobre el set de
# 29 columnas, una familia a la vez y con la partición de selección:
# - **Bloque U:** distancia al mínimo de riesgo (`|líneas − 8|`, `|inmuebles − 1.5|`,
#   `|non_re_lines − 6|`) y bandera `re_none` (sin inmuebles).
# - **Razones** que un árbol no arma fácilmente: inmuebles por año de vida adulta, líneas por año,
#   atrasos por línea, proporción de inmuebles y deuda por línea.

# %%
ol, re_ = X[OPEN_LINES], X[RE_LOANS]
anios_adulto = (X["age"] - 17).clip(lower=1)
CANDIDATAS = {
    "+ bloque U": pd.DataFrame({"open_lines_u": (ol - 8).abs(), "re_u": (re_ - 1.5).abs(),
                                "non_re_u": (X["non_re_lines"] - 6).abs(),
                                "re_none": (re_ == 0).astype(int)}),
    "+ re_per_year": (re_ / anios_adulto).rename("re_per_year"),
    "+ lines_per_year": (ol / anios_adulto).rename("lines_per_year"),
    "+ late_per_line": (X["total_late"].fillna(0) / ol.clip(lower=1)).rename("late_per_line"),
    "+ re_share": (re_ / ol.clip(lower=1)).rename("re_share"),
    "+ debt_per_line": (X["debt_amount"] / (ol + 1)).rename("debt_per_line"),
}
for k, extra in CANDIDATAS.items():
    auc_sel[k] = fold_aucs(lgb_ref, pd.concat([X, extra], axis=1), SPLITS_SEL)
tabla_candidatas = pareada({k: auc_sel[k] for k in CANDIDATAS}, auc_sel["set_29"])
display(tabla_candidatas)
tiempo("2.4")

# %% [markdown]
# **Lectura (2.2–2.4):**
# - **La hipótesis del EDA se confirma.** Quitar el bloque de estructura de crédito cuesta del orden
#   de −0.003 de AUC en todos los folds: es de los efectos más grandes medidos en el proyecto (todo
#   el feature engineering de `prepare()` aporta ~+0.001). La señal es real.
# - **El árbol aprende la U solo:** la contribución SHAP es alta con 0 líneas, mínima en el centro y
#   vuelve a subir; lo mismo con los inmuebles.
# - **Transformarlas a mano no aporta a los árboles:** ninguna familia supera Δ > 2·EE (ver tabla).
#   Se descartan del set de árboles.
# - **Dónde sí sirve la no linealidad explícita: en el modelo lineal.** La logística no puede
#   representar una U con un coeficiente; con WOE sí (sección 4.4). Así, la señal de estas
#   variables entra al ensamble por dos vías distintas: los árboles con la variable cruda y la
#   logística con su WOE.

# %% [markdown]
# ## 3. Elección del set fijo
# Se comparan los sets candidatos de las tres ramas con **dos familias de modelos** (LightGBM de
# referencia y XGBoost 2b de JAE), en la partición de selección. El set se elige solo si su
# ventaja se sostiene en ambos modelos.
#
# | Set | Columnas | Origen |
# |---|---|---|
# | `crudas_10` | 10 | variables originales, sin limpieza |
# | `minimo_16` | 16 | Gustavo: limpias + 4 banderas + `total_late` + `any_late` |
# | `set_29` | 29 | `prepare()` + `no_credit_lines` (features-woe) |

# %%
RAW = [c for c in train.columns if c not in (TARGET, ID)]
SETS = {
    "crudas_10": train[RAW],
    "minimo_16": pd.concat([clean(train[RAW]), X[["total_late", "any_late"]]], axis=1),
    "set_29": X,
}
auc_sets = {"lightgbm": {"set_29": auc_sel["set_29"]}, "xgboost_2b": {}}
for nombre, Xs in SETS.items():
    if nombre != "set_29":
        auc_sets["lightgbm"][nombre] = fold_aucs(lgb_ref, Xs, SPLITS_SEL)
    auc_sets["xgboost_2b"][nombre] = fold_aucs(xgb_2b, Xs, SPLITS_SEL)
for modelo, res in auc_sets.items():
    print(modelo, "· referencia = set_29")
    display(pareada(res, res["set_29"]))
tiempo("3")

# %% [markdown]
# **Decisión: set fijo = `prepare()` con `no_credit_lines` (29 columnas).**
# - Es el mejor en ambas familias de modelos. Contra el mínimo de 16 la ventaja es pequeña, pero
#   consistente en los dos modelos. En la prueba de Gustavo (XGBoost depth 4) empataban; con
#   LightGBM con submuestreo de columnas, las variables derivadas sí ayudan.
# - Las transformaciones nuevas de líneas/inmuebles (sección 2.4) no entran: no pasan el criterio y
#   agregar columnas que no aportan solo diluye `colsample_bytree`.
# - `no_credit_lines` se conserva: no cambia el AUC de los árboles, documenta el extremo de la U y
#   permite comparar 1 a 1 con `lightgbm_tuned`, que se entrenó con estas mismas 29 columnas.
#
# Desde aquí **las variables no cambian**: solo cambian los modelos.

# %% [markdown]
# ## 4. Modelos base y tuning (partición de búsqueda, semilla 42)
# Cuatro modelos con sesgos distintos, para que el ensamble tenga diversidad real:
#
# | Modelo | Por qué |
# |---|---|
# | **LightGBM** | El mejor modelo individual hasta ahora; crecimiento por hojas |
# | **XGBoost** | Crecimiento por niveles (otra estructura de árbol); el mejor score público (`jae_2b`) |
# | **ExtraTrees** | *Bagging* con cortes aleatorios: errores poco correlacionados con el *boosting* |
# | **Logística + WOE** | Aditiva y lineal en WOE; captura las U con los bins del EDA |
#
# ### 4.1 LightGBM: búsqueda aleatoria + regla de 1 EE pareado
# Cada configuración se entrena en los 5 folds de búsqueda con `learning_rate=0.05` y *early
# stopping* sobre la validación del fold. Se guarda el AUC **de cada fold** para poder comparar
# configuraciones de forma pareada. La primera configuración es la de `lightgbm_tuned`.
#
# **Nota de método (aprendida en una primera ejecución de este notebook).** Con el EE *no pareado*
# (desviación entre folds / √5 ≈ 0.0016), las 20 configuraciones quedaban "empatadas" con la
# mejor, porque la diferencia de dificultad entre folds (~0.0035) es mucho mayor que la diferencia
# entre configuraciones (~0.0003). La regla elegía entonces la más simple (`num_leaves=7`), que en
# la confirmación perdía −0.0005 contra `lightgbm_tuned` en los 5 folds. El EE pareado elimina la
# dificultad de cada fold y sí distingue configuraciones.

# %%
rng = np.random.default_rng(SEED)
N_ITER_LGB = 20
LGB_KEYS = ["num_leaves", "min_child_samples", "subsample", "colsample_bytree",
            "reg_lambda", "reg_alpha", "min_split_gain"]


def muestrear_lgb():
    return {"num_leaves": int(rng.integers(6, 40)),
            "min_child_samples": int(rng.integers(50, 800)),
            "subsample": float(rng.uniform(0.6, 1.0)),
            "colsample_bytree": float(rng.uniform(0.3, 0.9)),
            "reg_lambda": float(10 ** rng.uniform(-2, 1.5)),
            "reg_alpha": float(10 ** rng.uniform(-2, 1)),
            "min_split_gain": float(rng.uniform(0, 0.5))}


def lgb_es(p, lr):
    """LightGBM con muchos árboles; el early stopping decide cuántos se usan."""
    return LGBMClassifier(**p, learning_rate=lr, n_estimators=10_000, subsample_freq=1,
                          metric="auc", random_state=SEED, verbose=-1, n_jobs=N_JOBS)


def cv_early_stopping(model, lr, splits=SPLITS_SEARCH):
    """Entrena por fold con early stopping sobre la validación del fold.

    Devuelve el AUC de cada fold (en su mejor iteración) y la mejor iteración de cada fold.
    El AUC queda un poco optimista (la validación elige la iteración), pero igual para todas las
    configuraciones, así que sirve para ordenarlas.
    """
    stop = int(5 / lr)
    aucs, iters = [], []
    for tr, va in splits:
        m = clone(model)
        eval_set = [(X.iloc[va], y.iloc[va])]
        if isinstance(m, LGBMClassifier):
            m.fit(X.iloc[tr], y.iloc[tr], eval_set=eval_set,
                  callbacks=[lgb.early_stopping(stop, verbose=False)])
            iters.append(m.best_iteration_)
        else:
            m.set_params(early_stopping_rounds=stop)
            m.fit(X.iloc[tr], y.iloc[tr], eval_set=eval_set, verbose=False)
            iters.append(m.best_iteration + 1)
        aucs.append(roc_auc_score(y.iloc[va], m.predict_proba(X.iloc[va])[:, 1]))
    return np.array(aucs), np.array(iters)


def buscar(configs, fabrica, lr=0.05):
    """Evalúa cada configuración y la compara fold por fold contra la mejor."""
    filas, folds = [], []
    for p in configs:
        a, it = cv_early_stopping(fabrica(p, lr), lr)
        folds.append(a)
        filas.append({**p, "auc": a.mean(), "arboles": int(it.mean())})
    df = pd.DataFrame(filas)
    d = np.array(folds) - folds[int(df["auc"].idxmax())]
    df["delta_vs_mejor"] = d.mean(axis=1)
    df["ee_pareado"] = d.std(axis=1, ddof=1) / np.sqrt(d.shape[1])
    df["empata"] = df["delta_vs_mejor"] >= -df["ee_pareado"]
    return df.sort_values("auc", ascending=False)


def regla_1ee(df, simple_primero: dict):
    """Entre las configuraciones que empatan con la mejor (1 EE pareado), la más regularizada.

    `simple_primero` = {parámetro: ascendente?}, en orden de prioridad.
    """
    cerca = df[df["empata"]]
    cerca = cerca.sort_values(list(simple_primero), ascending=list(simple_primero.values()))
    return cerca.iloc[0], len(cerca)


configs_lgb = [{k: LGB_REF[k] for k in LGB_KEYS}] + [muestrear_lgb() for _ in range(N_ITER_LGB - 1)]
busq_lgb = buscar(configs_lgb, lgb_es)
display(busq_lgb.head(10).round(5))
tiempo("4.1 búsqueda")

# Menos hojas = más simple; a igual número de hojas, más observaciones por hoja
elegida_lgb, n_cerca = regla_1ee(busq_lgb, {"num_leaves": True, "min_child_samples": False})
print(f"{n_cerca} configuraciones empatan con la mejor (1 EE pareado); se elige la más simple:")
display(busq_lgb.loc[[elegida_lgb.name]].round(5))

# %%
P_LGB = {k: (int(elegida_lgb[k]) if k in ("num_leaves", "min_child_samples")
             else round(float(elegida_lgb[k]), 4)) for k in LGB_KEYS}
a02, it02 = cv_early_stopping(lgb_es(P_LGB, 0.02), 0.02)
N_LGB = int(it02.mean())
print(f"lr=0.02: árboles por fold {list(it02)} → {N_LGB} | AUC (búsqueda) {a02.mean():.5f}")


def lightgbm_06():
    return LGBMClassifier(**P_LGB, learning_rate=0.02, n_estimators=N_LGB, subsample_freq=1,
                          random_state=SEED, verbose=-1, n_jobs=N_JOBS)


tiempo("4.1")

# %% [markdown]
# ### 4.2 XGBoost: búsqueda aleatoria + regla de 1 EE pareado
# Mismo procedimiento. La primera configuración es la 2b de JAE.

# %%
N_ITER_XGB = 14
XGB_KEYS = ["max_depth", "min_child_weight", "subsample", "colsample_bytree",
            "reg_lambda", "reg_alpha", "gamma"]


def muestrear_xgb():
    return {"max_depth": int(rng.integers(3, 7)),
            "min_child_weight": float(10 ** rng.uniform(0, 1.7)),
            "subsample": float(rng.uniform(0.5, 1.0)),
            "colsample_bytree": float(rng.uniform(0.4, 1.0)),
            "reg_lambda": float(10 ** rng.uniform(-1, 1.7)),
            "reg_alpha": float(10 ** rng.uniform(-3, 1)),
            "gamma": float(rng.uniform(0, 2))}


def xgb_es(p, lr):
    """XGBoost con muchos árboles; el early stopping decide cuántos se usan."""
    return XGBClassifier(**p, learning_rate=lr, n_estimators=10_000, eval_metric="auc",
                         tree_method="hist", random_state=SEED, n_jobs=N_JOBS)


configs_xgb = [{k: XGB_2B.get(k, 0.0) for k in XGB_KEYS}]  # 2b de JAE (sin reg_alpha)
configs_xgb += [muestrear_xgb() for _ in range(N_ITER_XGB - 1)]
busq_xgb = buscar(configs_xgb, xgb_es)
display(busq_xgb.head(10).round(5))
elegida_xgb, n_cerca = regla_1ee(busq_xgb, {"max_depth": True, "min_child_weight": False})
print(f"{n_cerca} configuraciones empatan con la mejor (1 EE pareado); se elige la más simple:")
display(busq_xgb.loc[[elegida_xgb.name]].round(5))

P_XGB = {k: (int(elegida_xgb[k]) if k == "max_depth" else round(float(elegida_xgb[k]), 4))
         for k in XGB_KEYS}
a02, it02 = cv_early_stopping(xgb_es(P_XGB, 0.02), 0.02)
N_XGB = int(it02.mean())
print(f"lr=0.02: árboles por fold {list(it02)} → {N_XGB} | AUC (búsqueda) {a02.mean():.5f}")


def xgboost_06():
    return XGBClassifier(**P_XGB, learning_rate=0.02, n_estimators=N_XGB, tree_method="hist",
                         random_state=SEED, n_jobs=N_JOBS)


tiempo("4.2")

# %% [markdown]
# ### 4.3 ExtraTrees
# Rejilla chica: tamaño mínimo de hoja (controla el suavizado de las probabilidades) y fracción
# de variables por corte. Maneja los `NaN` de forma nativa (scikit-learn ≥ 1.6).

# %%
filas = []
for leaf, feat in product([15, 30, 100], [0.3, 0.6]):
    et = ExtraTreesClassifier(n_estimators=300, min_samples_leaf=leaf, max_features=feat,
                              n_jobs=N_JOBS, random_state=SEED)
    a = fold_aucs(et, X, SPLITS_SEARCH)
    filas.append({"min_samples_leaf": leaf, "max_features": feat, "auc": a.mean(),
                  "ee": a.std(ddof=1) / np.sqrt(len(a))})
busq_et = pd.DataFrame(filas).sort_values("auc", ascending=False)
display(busq_et.round(5))
P_ET = {"min_samples_leaf": int(busq_et.iloc[0]["min_samples_leaf"]),
        "max_features": float(busq_et.iloc[0]["max_features"])}


def extratrees_06():
    return ExtraTreesClassifier(n_estimators=500, **P_ET, n_jobs=N_JOBS, random_state=SEED)


tiempo("4.3")

# %% [markdown]
# ### 4.4 Logística + WOE
# Base: `logreg_woe_ext` de features-woe (WOE de líneas e inmuebles con los bins del EDA, y de edad
# y utilización por deciles). Se prueba agregar el WOE de `non_re_lines` (la tercera variable en U)
# y la fuerza de la regularización. El WOE se ajusta dentro de cada fold (va en el `Pipeline`).

# %%
WOE_EXT = {**U_BINS, "age": 10, UTIL: 10}
WOE_EXT_NONRE = {**WOE_EXT, "non_re_lines": [-np.inf, 0, 1, 2, 4, 7, 10, 15, np.inf]}


def logreg_woe(bins, C=1.0):
    return Pipeline([("woe", WOEEncoder(bins=bins)),
                     ("imputar", SimpleImputer(strategy="median")),
                     ("escalar", StandardScaler()),
                     ("clf", LogisticRegression(C=C, max_iter=2000, random_state=SEED))])


auc_lr = {f"{nb} · C={C}": fold_aucs(logreg_woe(b, C), X, SPLITS_SEARCH)
          for (nb, b), C in product([("woe_ext", WOE_EXT), ("woe_ext + non_re", WOE_EXT_NONRE)],
                                    [0.1, 1.0])}
tabla_lr = pareada(auc_lr, auc_lr["woe_ext · C=1.0"])
display(tabla_lr)
mejor_lr = tabla_lr["auc"].idxmax()
fila = tabla_lr.loc[mejor_lr]
# Solo se cambia la referencia si la mejora es clara (> 2 EE)
LR_ELEGIDA = mejor_lr if fila["delta/EE"] > 2 else "woe_ext · C=1.0"
P_LR = {"bins": WOE_EXT_NONRE if "non_re" in LR_ELEGIDA else WOE_EXT,
        "C": float(LR_ELEGIDA.split("C=")[1])}
print("logística elegida:", LR_ELEGIDA)


def logreg_06():
    return logreg_woe(**P_LR)


tiempo("4.4")

# %% [markdown]
# ## 5. Ensamble (partición de selección)
# Con los cuatro modelos ya fijos, se calculan sus predicciones fuera de muestra (OOF) en la
# partición de selección (5×2). Con ellas se mide la diversidad y se eligen los pesos, sin volver a
# entrenar nada para cada combinación.

# %%
MODELOS = {"lightgbm": lightgbm_06, "xgboost": xgboost_06, "extratrees": extratrees_06,
           "logreg_woe": logreg_06}
auc_m, oof_m = {}, {}
for k, f in MODELOS.items():
    auc_m[k], oof_m[k] = cv_oof(f(), X, SPLITS_SEL)
auc_m["lightgbm_tuned (ref)"] = auc_sel["set_29"]
display(pareada(auc_m, auc_sel["set_29"]))
print("Correlación de Spearman entre predicciones OOF (repetición 1):")
display(pd.DataFrame({k: v[0] for k, v in oof_m.items()}).corr(method="spearman").round(4))
tiempo("5 OOF")

# %% [markdown]
# **Candidatos de ensamble** (promedio ponderado de probabilidades):
# - Promedio simple de cada subconjunto de modelos (no ajusta nada con el target).
# - Pesos optimizados en una rejilla de paso 0.1 (286 combinaciones).
#
# **Regla de elección:** los pesos optimizados se usan solo si superan al mejor promedio simple por
# más de 2 EE. Si no, se usa el promedio simple con menos modelos dentro de 1 EE del mejor.

# %%
NOMBRES = list(MODELOS)


def mezcla(pesos: dict):
    return sum(w * oof_m[k] for k, w in pesos.items() if w > 0)


cand = {}
for r in range(1, len(NOMBRES) + 1):
    for sub in combinations(NOMBRES, r):
        cand[" + ".join(sub)] = {k: 1 / r for k in sub}
simples = {k: aucs_from_oof(mezcla(w), SPLITS_SEL) for k, w in cand.items()}

rejilla = [w for w in product(np.arange(0, 11), repeat=len(NOMBRES)) if sum(w) == 10]
mejor_w, mejor_auc = None, -1
for w in rejilla:
    pesos = dict(zip(NOMBRES, np.array(w) / 10))
    a = aucs_from_oof(mezcla(pesos), SPLITS_SEL).mean()
    if a > mejor_auc:
        mejor_w, mejor_auc = pesos, a
nombre_opt = "óptimo " + " / ".join(f"{k}={v:.1f}" for k, v in mejor_w.items() if v > 0)
todos = {**simples, nombre_opt: aucs_from_oof(mezcla(mejor_w), SPLITS_SEL)}
n_modelos = {k: len(w) for k, w in cand.items()}
n_modelos[nombre_opt] = sum(v > 0 for v in mejor_w.values())
tabla_ens = pareada(todos, auc_m["lightgbm"]).sort_values("auc", ascending=False)
tabla_ens.insert(0, "n_modelos", tabla_ens.index.map(n_modelos))
print("Referencia: lightgbm (06) solo")
display(tabla_ens.head(10))

# %%
mejor_simple = max(simples, key=lambda k: simples[k].mean())
d_opt = todos[nombre_opt] - simples[mejor_simple]
ee_opt = d_opt.std(ddof=1) / np.sqrt(len(d_opt))
print(f"óptimo vs mejor promedio simple ({mejor_simple}): Δ={d_opt.mean():.5f}, EE={ee_opt:.5f}")
if d_opt.mean() > 2 * ee_opt:
    PESOS = {k: v for k, v in mejor_w.items() if v > 0}
else:
    ref_s = simples[mejor_simple]
    dentro = [k for k, a in simples.items()
              if (ref_s - a).mean() <= (ref_s - a).std(ddof=1) / np.sqrt(len(a))]
    elegido = min(dentro, key=lambda k: (len(k.split(" + ")), -simples[k].mean()))
    PESOS = cand[elegido]
print("Ensamble elegido:", {k: round(v, 3) for k, v in PESOS.items()})

# Revisión: mezclar por rangos en lugar de probabilidades
rank_oof = [sum(w * rankdata(oof_m[k][r]) / len(y) for k, w in PESOS.items())
            for r in range(len(SPLITS_SEL) // N_SPLITS)]
print("AUC promedio por probabilidades:", aucs_from_oof(mezcla(PESOS), SPLITS_SEL).mean().round(5),
      "| por rangos:", aucs_from_oof(np.array(rank_oof), SPLITS_SEL).mean().round(5))
tiempo("5")

# %% [markdown]
# ## 6. Confirmación en la partición estándar (semilla 985) y registro
# Aquí no se decide nada: se mide lo que ya se eligió, con la misma partición de toda la bitácora,
# y se compara fold por fold contra `lightgbm_tuned`.

# %%
auc_std, oof_std = {}, {}
for k, f in {"lightgbm_tuned (ref)": lambda: lgb_ref, **MODELOS}.items():
    auc_std[k], oof_std[k] = cv_oof(f(), X, SPLITS_STD)
oof_ens_std = sum(w * oof_std[k] for k, w in PESOS.items())
auc_std["ensamble_06"] = aucs_from_oof(oof_ens_std, SPLITS_STD)
conf = pareada(auc_std, auc_std["lightgbm_tuned (ref)"])
display(conf)
display(pd.DataFrame(auc_std, index=[f"fold {i + 1}" for i in range(N_SPLITS)]).round(5))
tiempo("6")

# %%
FEATURES_DESC = "prepare() - 29 columnas (set fijo 06)"
DESC_PESOS = ", ".join(f"{k}={v:.2f}" for k, v in PESOS.items())
REGISTROS = {
    "lightgbm_06": ("LGBMClassifier", f"06; búsqueda 42 + regla 1EE; lr=0.02, {N_LGB} árboles; {P_LGB}"),
    "xgboost_06": ("XGBClassifier", f"06; búsqueda 42 + regla 1EE; lr=0.02, {N_XGB} árboles; {P_XGB}"),
    "extratrees_06": ("ExtraTreesClassifier", f"06; 500 árboles; {P_ET}"),
    "logreg_woe_06": ("woe + imputar + escalar + clf", f"06; {LR_ELEGIDA}"),
    "ensamble_06": ("promedio ponderado", f"06; pesos elegidos en partición 7 (5x2): {DESC_PESOS}"),
}
clave = {"lightgbm_06": "lightgbm", "xgboost_06": "xgboost", "extratrees_06": "extratrees",
         "logreg_woe_06": "logreg_woe", "ensamble_06": "ensamble_06"}
for nombre, (modelo, notas) in REGISTROS.items():
    a = auc_std[clave[nombre]]
    log_experiment(nombre=nombre, features=FEATURES_DESC, modelo=modelo,
                   cv_auc_mean=a.mean(), cv_auc_std=a.std(), notas=notas)
read_log().sort_values("cv_auc_mean", ascending=False).head(10)[
    ["nombre", "features", "cv_auc_mean", "cv_auc_std", "kaggle_score"]]

# %% [markdown]
# ## 7. ¿Cuánto ruido tiene el leaderboard?
# Se simula con las predicciones OOF de la partición estándar: se toman 2,000 submuestras del
# tamaño del **público** (30% de 45,000 = 13,500 filas) y del **privado** (45,000 filas), y se
# calcula el AUC de `lightgbm_tuned` y del ensamble en cada una.

# %%
rs = np.random.default_rng(0)
p_ref, p_ens = oof_std["lightgbm_tuned (ref)"][0], oof_ens_std[0]
sim = {}
for nombre, n in [("público (13,500)", 13_500), ("privado (45,000)", 45_000)]:
    a_ref, a_ens = [], []
    for _ in range(2000):
        idx = rs.choice(len(y), n, replace=False)
        a_ref.append(roc_auc_score(y.iloc[idx], p_ref[idx]))
        a_ens.append(roc_auc_score(y.iloc[idx], p_ens[idx]))
    a_ref, a_ens = np.array(a_ref), np.array(a_ens)
    sim[nombre] = {"desv. AUC de un modelo": a_ref.std(),
                   "Δ medio (ens − ref)": (a_ens - a_ref).mean(),
                   "desv. del Δ": (a_ens - a_ref).std(),
                   "P(ensamble gana)": (a_ens > a_ref).mean(),
                   "_d": a_ens - a_ref}
display(pd.DataFrame({k: {kk: vv for kk, vv in v.items() if kk != "_d"}
                      for k, v in sim.items()}).T.round(5))
fig, ax = plt.subplots(figsize=(8, 3.5))
for k, v in sim.items():
    ax.hist(v["_d"], bins=60, alpha=0.6, label=k)
ax.axvline(0, c="k", lw=1)
ax.set_xlabel("AUC(ensamble) − AUC(lightgbm_tuned) en la submuestra")
ax.legend()
plt.tight_layout()
plt.show()
tiempo("7")

# %% [markdown]
# **Cómo leerlo:** la desviación del AUC de un solo modelo en una muestra del tamaño del público
# indica cuánto puede moverse el score público solo por qué filas tocaron. El Δ entre dos modelos
# varía mucho menos (sus errores están correlacionados), pero aun así, una ventaja real de
# milésimas puede no verse en el público. Por eso se decide con la CV pareada y no envío por envío.

# %% [markdown]
# ## 8. Submissions
# Cada modelo se entrena con el 100% de `train`; `test` solo se transforma. Los archivos quedan en
# `data/processed/` (fuera de git). Después de subirlos a Kaggle:
# `set_kaggle_score("ensamble_06", <score>)`.

# %%
miembros = {"lightgbm": lightgbm_06(), "xgboost": xgboost_06(), "extratrees": extratrees_06(),
            "logreg_woe": logreg_06()}
ensamble_06 = VotingClassifier([(k, miembros[k]) for k in PESOS], voting="soft",
                               weights=[PESOS[k] for k in PESOS])
sub_ens = make_submission(ensamble_06, X, y, X_test, test[ID], sample, "submission_ensamble_06.csv")
sub_lgb = make_submission(lightgbm_06(), X, y, X_test, test[ID], sample,
                          "submission_lightgbm_06.csv")
print("Spearman entre ambos submissions:",
      round(pd.Series(sub_ens["SeriousDlqin2yrs"]).corr(sub_lgb["SeriousDlqin2yrs"],
                                                        method="spearman"), 4))

CONFIG = {"features": FEATURES_DESC, "lightgbm": {**P_LGB, "learning_rate": 0.02,
                                                  "n_estimators": N_LGB},
          "xgboost": {**P_XGB, "learning_rate": 0.02, "n_estimators": N_XGB},
          "extratrees": {**P_ET, "n_estimators": 500},
          "logreg_woe": {"variante": LR_ELEGIDA}, "pesos": PESOS}
(ROOT / "src/config").mkdir(parents=True, exist_ok=True)
(ROOT / "src/config/ensamble_06.json").write_text(json.dumps(CONFIG, indent=2, default=float))
print(json.dumps(CONFIG, indent=2, default=float))
tiempo("8")

# %% [markdown]
# ## 9. Conclusiones
# *(se completan con los resultados de la ejecución)*
