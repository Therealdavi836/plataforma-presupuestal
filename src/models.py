"""Modelos de estimación del recaudo mensual por rubro.

Objetivo: RECAUDO MES de cada rubro hoja, en escala log1p (los montos van de 0 a miles de
millones). Solo se usan variables conocidas ANTES de que cierre el mes:
presupuesto (inicial, adición, rebaja, definitivo), recaudo acumulado anterior, ritmo
histórico del rubro, mes y grupo presupuestal. TOTAL RECAUDO y RECAUDO MES nunca entran
como predictores.

Validación: expansiva en el tiempo (entrena con meses < t, evalúa en t). Con 5 meses de
datos esto es un prototipo; las métricas son indicativas, no una garantía de pronóstico.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# log_inicial se descarta: es casi idéntica a log_definitivo (multicolinealidad).
ESCALABLES = ["log_definitivo", "log_recaudo_anterior", "log_ritmo_prev", "mes_idx"]
# Ya acotadas por construcción. No se estandarizan: en los primeros meses casi no varían
# (pocas modificaciones presupuestales) y dividir por una desviación ~0 haría explotar
# los modelos lineales al aparecer modificaciones en meses posteriores.
ACOTADAS = ["mod_rel", "ejec_previa"]
NUMERICAS = ESCALABLES + ACOTADAS
CATEGORICAS = ["grupo"]
OBJETIVO = "y"


def construir_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Features y objetivo. Excluye enero (sin historia: recaudo anterior = 0)."""
    p = panel.copy()
    p = p[p.mes_idx >= 2].copy()
    p["log_definitivo"] = np.log1p(p.definitivo)
    p["log_recaudo_anterior"] = np.log1p(p.recaudo_anterior)
    p["ritmo_prev"] = p.recaudo_anterior / (p.mes_idx - 1)
    p["log_ritmo_prev"] = np.log1p(p.ritmo_prev)
    p["mod_rel"] = ((p.adicion - p.rebaja) / p.inicial.clip(lower=1)).clip(-1, 2)
    p["ejec_previa"] = np.where(
        p.definitivo > 0, p.recaudo_anterior / p.definitivo, 0.0
    ).clip(0, 2)
    p[OBJETIVO] = np.log1p(p.recaudo_mes)
    return p.reset_index(drop=True)


def _preprocesador(escalar: bool) -> ColumnTransformer:
    esc = StandardScaler() if escalar else "passthrough"
    return ColumnTransformer(
        [("esc", esc, ESCALABLES),
         ("acot", "passthrough", ACOTADAS),
         ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAS)]
    )


def definir_modelos(semilla: int = 42) -> dict[str, Pipeline]:
    return {
        "Regresión lineal múltiple": Pipeline(
            [("pre", _preprocesador(True)), ("m", LinearRegression())]),
        "Ridge": Pipeline(
            [("pre", _preprocesador(True)), ("m", Ridge(alpha=5.0))]),
        "Lasso": Pipeline(
            [("pre", _preprocesador(True)), ("m", Lasso(alpha=0.05, max_iter=20000))]),
        "Random Forest": Pipeline(
            [("pre", _preprocesador(False)),
             ("m", RandomForestRegressor(
                 n_estimators=300, min_samples_leaf=2, random_state=semilla, n_jobs=-1))]),
    }


def predecir(modelo: Pipeline, X: pd.DataFrame, definitivo: pd.Series) -> np.ndarray:
    """Predicción en pesos. Se acota entre 0 y el presupuesto definitivo del rubro:
    un recaudo mensual mayor al presupuesto anual completo no es plausible y evita que
    los modelos lineales extrapolen con rubros fuera de rango."""
    log_pred = modelo.predict(X[NUMERICAS + CATEGORICAS])
    tope = np.log1p(np.maximum(np.asarray(definitivo, dtype=float), 0.0))
    return np.expm1(np.clip(log_pred, 0.0, tope))


def metricas(real: np.ndarray, est: np.ndarray) -> dict[str, float]:
    """Métricas en pesos (escala original). WAPE evita el problema de MAPE con ceros."""
    real = np.asarray(real, dtype=float)
    est = np.asarray(est, dtype=float)
    return {
        "MAE": mean_absolute_error(real, est),
        "RMSE": float(np.sqrt(mean_squared_error(real, est))),
        "R2": r2_score(real, est) if len(real) > 1 else np.nan,
        "WAPE": float(np.abs(real - est).sum() / max(real.sum(), 1.0)),
    }


def validacion_expansiva(feats: pd.DataFrame, semilla: int = 42):
    """Entrena con meses anteriores y prueba en el siguiente.

    Devuelve (tabla de métricas, predicciones fuera de muestra).
    Incluye dos referencias sin aprendizaje: ritmo histórico y persistencia simple.
    """
    meses = sorted(feats.mes_idx.unique())
    pruebas = [m for m in meses if m >= 3]  # al menos un mes de entrenamiento
    filas, oof = [], []
    modelos = definir_modelos(semilla)
    X_cols = NUMERICAS + CATEGORICAS

    for m in pruebas:
        tr, te = feats[feats.mes_idx < m], feats[feats.mes_idx == m]
        base = te[["rubro", "mes_idx", "recaudo_mes"]].copy()

        # Referencia: ritmo histórico (promedio mensual acumulado)
        base["Ritmo histórico (referencia)"] = te.ritmo_prev.values
        for nombre, mod in modelos.items():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mod.fit(tr[X_cols], tr[OBJETIVO])
                base[nombre] = predecir(mod, te, te.definitivo)
        oof.append(base)

    oof = pd.concat(oof, ignore_index=True)
    for nombre in [c for c in oof.columns if c not in ("rubro", "mes_idx", "recaudo_mes")]:
        fila = {"modelo": nombre, **metricas(oof.recaudo_mes, oof[nombre])}
        # Error en escala log: más justo entre rubros grandes y pequeños
        fila["MAE_log"] = float(np.mean(np.abs(np.log1p(oof.recaudo_mes) - np.log1p(oof[nombre]))))
        filas.append(fila)
    tabla = pd.DataFrame(filas).sort_values("MAE_log").reset_index(drop=True)
    return tabla, oof


def entrenar_final(feats: pd.DataFrame, nombre: str, semilla: int = 42) -> Pipeline:
    mod = definir_modelos(semilla)[nombre]
    mod.fit(feats[NUMERICAS + CATEGORICAS], feats[OBJETIVO])
    return mod


def coeficientes(modelo: Pipeline) -> pd.DataFrame:
    """Coeficientes estandarizados de un modelo lineal (interpretación)."""
    pre, m = modelo.named_steps["pre"], modelo.named_steps["m"]
    nombres = list(pre.get_feature_names_out())
    return (
        pd.DataFrame({"variable": nombres, "coeficiente": m.coef_})
        .assign(abs_coef=lambda d: d.coeficiente.abs())
        .sort_values("abs_coef", ascending=False)
        .drop(columns="abs_coef")
        .reset_index(drop=True)
    )


def estimar_siguiente_mes(panel: pd.DataFrame, modelo: Pipeline) -> pd.DataFrame:
    """Estimación del recaudo del mes siguiente al último cargado, por rubro."""
    ult = panel.mes_idx.max()
    base = panel[panel.mes_idx == ult].copy()
    sig = base.copy()
    sig["mes_idx"] = ult + 1
    sig["recaudo_anterior"] = base.total_recaudo.values  # acumulado al cierre del último mes
    f = sig.copy()
    f["log_definitivo"] = np.log1p(f.definitivo)
    f["log_recaudo_anterior"] = np.log1p(f.recaudo_anterior)
    f["log_ritmo_prev"] = np.log1p(f.recaudo_anterior / (f.mes_idx - 1))
    f["mod_rel"] = ((f.adicion - f.rebaja) / f.inicial.clip(lower=1)).clip(-1, 2)
    f["ejec_previa"] = np.where(
        f.definitivo > 0, f.recaudo_anterior / f.definitivo, 0.0).clip(0, 2)
    pred = predecir(modelo, f, f.definitivo)
    out = base[["rubro", "descripcion", "definitivo", "total_recaudo"]].copy()
    out["mes_estimado"] = ult + 1
    out["recaudo_mes_estimado"] = pred
    return out.reset_index(drop=True)
