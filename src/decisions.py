"""Motor de decisiones: clasificación de ejecución, proyecciones de cierre y alertas.

Todas las reglas y umbrales son criterios de diseño del prototipo (configurables), no
categorías oficiales de la Alcaldía. Las proyecciones son escenarios, no pronósticos
validados: con 5 meses de datos no se puede estimar estacionalidad anual.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Umbrales:
    """Umbrales relativos al ritmo lineal esperado (mes/12)."""
    prioritaria: float = 0.50   # ejecución < 50 % del ritmo esperado
    seguimiento: float = 0.85   # entre 50 % y 85 %
    por_encima: float = 1.10    # > 110 % del ritmo
    presupuesto_minimo: float = 50_000_000   # ignora rubros pequeños en alertas
    modificacion_relevante: float = 0.10     # |adición − rebaja| / inicial


CATEGORIAS = [
    "Recaudo excedente", "Atención prioritaria", "Seguimiento",
    "En ritmo", "Por encima del ritmo", "Sin presupuesto",
]


def clasificar(ejecucion: float, mes_idx: int, u: Umbrales) -> str:
    if not np.isfinite(ejecucion):
        return "Sin presupuesto"
    if ejecucion > 1:
        return "Recaudo excedente"
    razon = ejecucion / (mes_idx / 12)
    if razon < u.prioritaria:
        return "Atención prioritaria"
    if razon < u.seguimiento:
        return "Seguimiento"
    if razon <= u.por_encima:
        return "En ritmo"
    return "Por encima del ritmo"


def situacion_al_mes(panel: pd.DataFrame, mes_idx: int, u: Umbrales) -> pd.DataFrame:
    """Foto de cada rubro hoja al cierre de un mes."""
    s = panel[panel.mes_idx == mes_idx].copy()
    s["ritmo_esperado"] = mes_idx / 12
    s["brecha_ritmo"] = s.ejecucion - s.ritmo_esperado
    s["categoria"] = [clasificar(e, mes_idx, u) for e in s.ejecucion]
    s["saldo"] = s.definitivo - s.total_recaudo
    return s.sort_values("definitivo", ascending=False).reset_index(drop=True)


def proyecciones_cierre(
    panel: pd.DataFrame, mes_idx: int, pred_siguiente: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Escenarios de cierre de vigencia por rubro (acumulado + meses restantes × ritmo).

    - ritmo_acumulado: promedio mensual desde enero.
    - ritmo_reciente: promedio de los últimos 2 meses (capta aceleración/desaceleración).
    - modelo_ml: recaudo del mes siguiente estimado por el modelo, repetido.
    Ninguno incorpora estacionalidad (p. ej. concentración del predial en el primer
    semestre); por eso se presentan como rango, no como pronóstico.
    """
    restantes = 12 - mes_idx
    actual = panel[panel.mes_idx == mes_idx].set_index("rubro")
    recientes = (
        panel[panel.mes_idx.between(mes_idx - 1, mes_idx)]
        .groupby("rubro").recaudo_mes.mean()
    )
    out = pd.DataFrame(index=actual.index)
    out["descripcion"] = actual.descripcion
    out["definitivo"] = actual.definitivo
    out["recaudo_acumulado"] = actual.total_recaudo
    out["cierre_ritmo_acumulado"] = actual.total_recaudo * 12 / mes_idx
    out["cierre_ritmo_reciente"] = actual.total_recaudo + restantes * recientes.reindex(out.index).fillna(0)
    if pred_siguiente is not None:
        est = pred_siguiente.set_index("rubro").recaudo_mes_estimado
        out["cierre_modelo_ml"] = actual.total_recaudo + restantes * est.reindex(out.index).fillna(0)
    for c in [c for c in out.columns if c.startswith("cierre_")]:
        out[f"{c}_pct"] = np.where(out.definitivo > 0, out[c] / out.definitivo, np.nan)
    return out.reset_index()


def generar_alertas(
    panel: pd.DataFrame, mes_idx: int, u: Umbrales, proy: pd.DataFrame
) -> pd.DataFrame:
    """Alertas priorizadas por rubro hoja. Cada alerta explica la regla que la activó."""
    s = situacion_al_mes(panel, mes_idx, u).set_index("rubro")
    p = proy.set_index("rubro")
    filas = []

    def alerta(rubro, severidad, regla, mensaje, monto):
        filas.append({
            "rubro": rubro, "descripcion": s.loc[rubro, "descripcion"],
            "severidad": severidad, "regla": regla, "mensaje": mensaje,
            "monto_referencia": float(monto),
        })

    for rubro, r in s.iterrows():
        grande = r.definitivo >= u.presupuesto_minimo
        brecha_cop = max(r.definitivo - r.total_recaudo, 0)

        if r.categoria == "Atención prioritaria" and grande:
            sev = "Alta" if r.total_recaudo == 0 else "Media"
            alerta(rubro, sev, "Ejecución muy por debajo del ritmo",
                   f"Ejecución {r.ejecucion:.1%} frente a un ritmo lineal de "
                   f"{r.ritmo_esperado:.1%}. Saldo por recaudar: ${brecha_cop/1e6:,.0f} M.",
                   brecha_cop)
        elif r.categoria == "Seguimiento" and grande:
            alerta(rubro, "Baja", "Ejecución algo por debajo del ritmo",
                   f"Ejecución {r.ejecucion:.1%} (ritmo lineal {r.ritmo_esperado:.1%}).",
                   brecha_cop)

        if r.categoria == "Recaudo excedente":
            exceso = r.total_recaudo - r.definitivo
            alerta(rubro, "Media", "Recaudo superior al presupuesto definitivo",
                   f"Recaudo supera el definitivo en ${exceso/1e6:,.1f} M "
                   f"({r.ejecucion:.1%}). Evaluar una adición presupuestal.", exceso)

        mod = (r.adicion - r.rebaja)
        if r.inicial > 0 and abs(mod) / r.inicial >= u.modificacion_relevante and grande:
            signo = "adición" if mod > 0 else "rebaja"
            alerta(rubro, "Baja", "Modificación presupuestal relevante",
                   f"Neto de {signo} equivale a {abs(mod)/r.inicial:.0%} del presupuesto inicial.",
                   abs(mod))

        if r.recaudo_mes == 0 and r.total_recaudo > 0 and grande and mes_idx >= 3:
            alerta(rubro, "Media", "Sin recaudo en el mes",
                   "Rubro con recaudo previo pero sin ingresos en el último mes.",
                   brecha_cop)

    # Proyección: brecha de cierre con el ritmo reciente (escenario conservador)
    for rubro, r in p.iterrows():
        if r.definitivo >= u.presupuesto_minimo and r.cierre_ritmo_reciente_pct < 0.60:
            falta = r.definitivo - r.cierre_ritmo_reciente
            alerta(rubro, "Alta" if r.cierre_ritmo_reciente_pct < 0.40 else "Media",
                   "Proyección de cierre baja (ritmo reciente)",
                   f"Con el ritmo de los últimos 2 meses cerraría en "
                   f"{r.cierre_ritmo_reciente_pct:.0%} del definitivo "
                   f"(brecha ≈ ${falta/1e6:,.0f} M). Escenario indicativo, sin estacionalidad.",
                   falta)

    if not filas:
        return pd.DataFrame(columns=["rubro", "descripcion", "severidad", "regla",
                                     "mensaje", "monto_referencia"])
    a = pd.DataFrame(filas)
    orden = {"Alta": 0, "Media": 1, "Baja": 2}
    a["_o"] = a.severidad.map(orden)
    return (a.sort_values(["_o", "monto_referencia"], ascending=[True, False])
             .drop(columns="_o").reset_index(drop=True))


def resumen_ejecutivo(serie: pd.DataFrame, mes_idx: int) -> dict:
    r = serie[serie.mes_idx == mes_idx].iloc[0]
    return {
        "mes": r.periodo,
        "inicial": r.inicial,
        "definitivo": r.definitivo,
        "recaudo_acumulado": r.total_recaudo,
        "recaudo_mes": r.recaudo_mes,
        "ejecucion": r.ejecucion,
        "ritmo_esperado": mes_idx / 12,
        "saldo": r.definitivo - r.total_recaudo,
        "modificacion_neta": r.adicion - r.rebaja,
    }
