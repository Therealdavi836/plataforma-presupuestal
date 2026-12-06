"""Carga, limpieza y validación contable de la ejecución presupuestal de ingresos.

Hallazgos estructurales del archivo (ver README):
- Enero, febrero, abril y mayo vienen a nivel de línea (con FUENTE). Sumadas
  reproducen exactamente el total del presupuesto (no hay doble conteo).
- Marzo viene como jerarquía de rubros (1, 1.1, 1.1.01, ...) sin FUENTE. Sumar
  sus filas duplicaría valores; el total consolidado es la fila de rubro "1".
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

MESES = [
    "ENERO", "FEBRERO", "MARZO", "ABRIL", "MAYO", "JUNIO",
    "JULIO", "AGOSTO", "SEPTIEMBRE", "OCTUBRE", "NOVIEMBRE", "DICIEMBRE",
]
MES_IDX = {m: i + 1 for i, m in enumerate(MESES)}

COLUMNAS_MONETARIAS = [
    "INICIAL", "ADICION", "REBAJA", "DEFINITIVO", "RECAUDO ANTERIOR",
    "RECAUDO MES", "TOTAL RECAUDO", "SALDO POR RECAUDAR", "SALDO POR EXCESO",
]

RENOMBRE = {
    "RUBRO": "rubro",
    "N/A": "n_a",
    "COSTOS": "costos",
    "DESCRIPCION": "descripcion",
    "FUENTE": "fuente",
    "NOMBRE FUENTE": "nombre_fuente",
    "INICIAL": "inicial",
    "ADICION": "adicion",
    "REBAJA": "rebaja",
    "TRASLADO POSITIVO": "traslado_positivo",
    "TRASLADO NEGATIVO": "traslado_negativo",
    "DEFINITIVO": "definitivo",
    "RECAUDO ANTERIOR": "recaudo_anterior",
    "RECAUDO MES": "recaudo_mes",
    "TOTAL RECAUDO": "total_recaudo",
    "SALDO POR RECAUDAR": "saldo_por_recaudar",
    "SALDO POR EXCESO": "saldo_por_exceso",
    "PERIODO": "periodo",
    "VIGENCIA": "vigencia",
}

MONETARIAS = [RENOMBRE[c] for c in COLUMNAS_MONETARIAS]


# El archivo fuente perdió algunas letras con tilde (p. ej. «Participaci n»). Se restauran
# solo patrones explícitos y verificables; no se intenta corregir nada más.
_REPARACIONES = [
    (r"(?<=ci) n\b", "ón"), (r"(?<=si) n\b", "ón"),
    (r"\bProp sito\b", "Propósito"), (r"\bprop sito\b", "propósito"),
    (r"\bp blic", "públic"), (r"\bcategor as\b", "categorías"),
    (r"\br gimen\b", "régimen"),
]


def reparar_tildes(serie: pd.Series) -> pd.Series:
    out = serie.copy()
    for patron, reemplazo in _REPARACIONES:
        out = out.str.replace(patron, reemplazo, regex=True)
    return out


def _a_numero(serie: pd.Series) -> pd.Series:
    limpio = (
        serie.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("$", "", regex=False)
        .str.strip()
    )
    return pd.to_numeric(limpio, errors="coerce")


def cargar_crudo(ruta: str | Path) -> pd.DataFrame:
    """Lee el CSV, convierte montos a número y agrega índice de mes."""
    df = pd.read_csv(ruta, dtype=str, keep_default_na=True)
    df.columns = [c.strip() for c in df.columns]
    for c in COLUMNAS_MONETARIAS:
        df[c] = _a_numero(df[c])
    df["COSTOS"] = _a_numero(df["COSTOS"])
    df["N/A"] = _a_numero(df["N/A"])
    df["TRASLADO POSITIVO"] = _a_numero(df["TRASLADO POSITIVO"])
    df["TRASLADO NEGATIVO"] = _a_numero(df["TRASLADO NEGATIVO"])
    df["VIGENCIA"] = _a_numero(df["VIGENCIA"]).astype("Int64")
    df["RUBRO"] = df["RUBRO"].str.strip()
    df["DESCRIPCION"] = reparar_tildes(df["DESCRIPCION"].str.strip())
    df["NOMBRE FUENTE"] = reparar_tildes(df["NOMBRE FUENTE"].str.strip())
    df["PERIODO"] = df["PERIODO"].str.strip().str.upper()
    df = df.rename(columns=RENOMBRE)
    df["mes_idx"] = df["periodo"].map(MES_IDX).astype(int)
    df["nivel"] = df["rubro"].str.count(r"\.") + 1
    df["es_jerarquia"] = df["fuente"].isna()
    return df


def reporte_calidad(df: pd.DataFrame) -> pd.DataFrame:
    """Chequeos contables sobre el archivo crudo (columnas ya renombradas)."""
    chequeos = []

    def agregar(nombre, cumple, detalle=""):
        chequeos.append(
            {"chequeo": nombre, "cumplen": int(cumple.sum()),
             "total": int(len(cumple)), "detalle": detalle}
        )

    agregar(
        "DEFINITIVO = INICIAL + ADICION − REBAJA",
        np.isclose(df.definitivo, df.inicial + df.adicion - df.rebaja),
    )
    agregar(
        "TOTAL RECAUDO = RECAUDO ANTERIOR + RECAUDO MES",
        np.isclose(df.total_recaudo, df.recaudo_anterior + df.recaudo_mes),
        "Las filas que no cumplen se marcan en `incoherente_recaudo`.",
    )
    agregar(
        "SALDO POR RECAUDAR = DEFINITIVO − TOTAL RECAUDO",
        np.isclose(df.saldo_por_recaudar, df.definitivo - df.total_recaudo)
        | (df.total_recaudo > df.definitivo),
        "Se admite desvío cuando hay recaudo en exceso.",
    )
    agregar(
        "SALDO POR EXCESO = máx(TOTAL RECAUDO − DEFINITIVO, 0)",
        np.isclose(
            df.saldo_por_exceso,
            np.maximum(df.total_recaudo - df.definitivo, 0),
        ),
    )
    agregar("Traslados positivos/negativos todos en cero",
            (df.traslado_positivo == 0) & (df.traslado_negativo == 0),
            "Columnas sin información: no se usan como predictores.")
    agregar("Sin duplicados exactos", ~df.duplicated(keep=False))
    agregar("FUENTE informada (excluye jerarquía de marzo)",
            df.fuente.notna() | df.es_jerarquia)
    return pd.DataFrame(chequeos)


def marcar_incoherencias(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["incoherente_recaudo"] = ~np.isclose(
        df.total_recaudo, df.recaudo_anterior + df.recaudo_mes
    )
    return df


def detalle_lineas(df: pd.DataFrame) -> pd.DataFrame:
    """Líneas con FUENTE (ene, feb, abr, may). Reproducen el total sin doble conteo."""
    d = df[~df.es_jerarquia].copy()
    d["ejecucion"] = np.where(d.definitivo > 0, d.total_recaudo / d.definitivo, np.nan)
    return d.reset_index(drop=True)


def jerarquia_marzo(df: pd.DataFrame) -> pd.DataFrame:
    return df[df.es_jerarquia].copy().reset_index(drop=True)


def jerarquia_sin_repetidos(df: pd.DataFrame) -> pd.DataFrame:
    """Jerarquía de marzo con un solo registro por código.

    Un código aparece dos veces (padre «Calidad» y su hijo «Calidad por Gratuidad»). En los
    meses de detalle ese código suma ambas líneas, que equivale a la fila de mayor
    presupuesto (el padre), así que esa es la que se conserva.
    """
    j = jerarquia_marzo(df)
    return (j.sort_values("definitivo", ascending=False)
             .drop_duplicates("rubro").sort_index().reset_index(drop=True))


def nombres_rubro(df: pd.DataFrame) -> dict[str, str]:
    """Nombre de cada rubro tomado de la jerarquía de marzo."""
    j = jerarquia_sin_repetidos(df)
    return dict(zip(j.rubro, j.descripcion))


def serie_total(df: pd.DataFrame) -> pd.DataFrame:
    """Totales consolidados por mes.

    Meses de detalle: suma de líneas. Marzo: fila de rubro '1' (consolidado).
    """
    det = detalle_lineas(df)
    sumas = (
        det.groupby(["periodo", "mes_idx"])[
            ["inicial", "adicion", "rebaja", "definitivo",
             "recaudo_anterior", "recaudo_mes", "total_recaudo"]
        ].sum().reset_index()
    )
    total_marzo = df[df.es_jerarquia & (df.rubro == "1")][
        ["periodo", "mes_idx", "inicial", "adicion", "rebaja", "definitivo",
         "recaudo_anterior", "recaudo_mes", "total_recaudo"]
    ]
    s = pd.concat([sumas, total_marzo]).sort_values("mes_idx").reset_index(drop=True)
    s["ejecucion"] = s.total_recaudo / s.definitivo
    s["ritmo_esperado"] = s.mes_idx / 12
    return s


def panel_rubro_mes(df: pd.DataFrame) -> pd.DataFrame:
    """Panel rubro × mes.

    - Meses de detalle: líneas agregadas por RUBRO (suma de vigencia actual/anterior,
      urbano/rural, etc.).
    - Marzo: fila de la jerarquía con el mismo RUBRO, solo para rubros hoja. Se valida
      con `consistente` que el recaudo anterior de cada mes encaje con el total del
      mes previo (si no encaja, la fila queda marcada).
    """
    det = detalle_lineas(df)
    cols = ["inicial", "adicion", "rebaja", "definitivo",
            "recaudo_anterior", "recaudo_mes", "total_recaudo"]
    g = det.groupby(["rubro", "periodo", "mes_idx"], as_index=False)[cols].sum()
    g["origen"] = "detalle"

    j = jerarquia_sin_repetidos(df)
    # Rubros "padre" en la jerarquía de marzo: en marzo suman a sus hijos, pero en
    # los meses de detalle son líneas residuales. Mezclar ambos significados
    # rompería la serie, así que el panel usa solo rubros hoja.
    codigos = set(j.rubro)
    padres = {r for r in codigos if any(o != r and o.startswith(r + ".") for o in codigos)}
    hojas_detalle = set(g.rubro) - padres
    g = g[g.rubro.isin(hojas_detalle)]

    m = j[j.rubro.isin(hojas_detalle)][["rubro", "periodo", "mes_idx"] + cols].copy()
    m["origen"] = "jerarquia_marzo"

    p = pd.concat([g, m], ignore_index=True).sort_values(["rubro", "mes_idx"])
    p = p.reset_index(drop=True)

    # Consistencia de acumulados mes a mes por rubro
    p["total_prev_mes"] = p.groupby("rubro").total_recaudo.shift(1)
    prev_idx = p.groupby("rubro").mes_idx.shift(1)
    p["consistente"] = np.where(
        prev_idx.notna() & (p.mes_idx - prev_idx == 1),
        np.isclose(p.recaudo_anterior, p.total_prev_mes, rtol=0.001, atol=1000),
        np.nan,
    )
    p = p.drop(columns="total_prev_mes")

    nombres = nombres_rubro(df)
    p["descripcion"] = p.rubro.map(nombres).fillna(p.rubro)
    p["grupo"] = p.rubro.apply(lambda r: ".".join(r.split(".")[:3]))
    p["ejecucion"] = np.where(p.definitivo > 0, p.total_recaudo / p.definitivo, np.nan)
    return p


def cargar_todo(ruta: str | Path) -> dict[str, pd.DataFrame]:
    crudo = marcar_incoherencias(cargar_crudo(ruta))
    return {
        "crudo": crudo,
        "calidad": reporte_calidad(crudo),
        "detalle": detalle_lineas(crudo),
        "jerarquia": jerarquia_marzo(crudo),
        "serie": serie_total(crudo),
        "panel": panel_rubro_mes(crudo),
    }
