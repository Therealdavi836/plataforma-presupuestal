"""Plataforma de analítica e inteligencia presupuestal — Alcaldía de Restrepo (Valle), 2026."""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data import MESES, cargar_todo
from src.decisions import (CATEGORIAS, Umbrales, generar_alertas, proyecciones_cierre,
                           resumen_ejecutivo, situacion_al_mes)
from src.models import (coeficientes, construir_features, entrenar_final,
                        estimar_siguiente_mes, validacion_expansiva)

RUTA_DATOS = Path(__file__).parent / "data" / "raw" / "ejecucion_ingresos_restrepo_2026.csv"
COLORES = {
    "Atención prioritaria": "#C0392B", "Seguimiento": "#E6A23C", "En ritmo": "#2E8B57",
    "Por encima del ritmo": "#2F6DB5", "Recaudo excedente": "#7B4FA3", "Sin presupuesto": "#9AA0A6",
}

st.set_page_config(page_title="Inteligencia presupuestal — Restrepo", page_icon="📊", layout="wide")


def millones(x: float) -> str:
    return f"${x / 1e6:,.0f} M"


@st.cache_data(show_spinner="Cargando datos…")
def datos():
    return cargar_todo(RUTA_DATOS)


@st.cache_data(show_spinner="Validando modelos…")
def laboratorio():
    d = datos()
    feats = construir_features(d["panel"])
    tabla, oof = validacion_expansiva(feats)
    return feats, tabla, oof


D = datos()
panel, serie = D["panel"], D["serie"]
feats, tabla_modelos, oof = laboratorio()
ultimo_mes = int(serie.mes_idx.max())

# ---------------------------------------------------------------- barra lateral
st.sidebar.title("Parámetros")
mes_sel = st.sidebar.select_slider(
    "Mes de análisis", options=list(range(1, ultimo_mes + 1)), value=ultimo_mes,
    format_func=lambda i: MESES[i - 1].title())
st.sidebar.subheader("Umbrales de ejecución")
st.sidebar.caption("Relativos al ritmo lineal esperado (mes/12). Criterios de diseño, no oficiales.")
u = Umbrales(
    prioritaria=st.sidebar.slider("Atención prioritaria si < … del ritmo", 0.1, 1.0, 0.50, 0.05),
    seguimiento=st.sidebar.slider("Seguimiento si < … del ritmo", 0.2, 1.2, 0.85, 0.05),
    por_encima=st.sidebar.slider("Por encima del ritmo si > …", 1.0, 2.0, 1.10, 0.05),
    presupuesto_minimo=st.sidebar.number_input(
        "Presupuesto mínimo para alertar (COP)", 0, 5_000_000_000, 50_000_000, 10_000_000),
)
modelo_nombre = st.sidebar.selectbox(
    "Modelo ML para estimaciones",
    [m for m in tabla_modelos.modelo if "referencia" not in m],
    index=[m for m in tabla_modelos.modelo if "referencia" not in m].index("Random Forest"))

modelo = entrenar_final(feats, modelo_nombre)
panel_mes = panel[panel.mes_idx <= mes_sel]
pred = estimar_siguiente_mes(panel_mes, modelo) if mes_sel >= 2 else None
sit = situacion_al_mes(panel, mes_sel, u)
proy = proyecciones_cierre(panel, mes_sel, pred)
alertas = generar_alertas(panel, mes_sel, u, proy)

st.title("Inteligencia presupuestal de ingresos")
st.caption("Alcaldía de Restrepo, Valle del Cauca · Vigencia 2026 · Prototipo de apoyo a la decisión "
           "(datos abiertos, Portal Nacional de Datos Abiertos)")

tabs = st.tabs(["1 · Resumen ejecutivo", "2 · Análisis de ingresos", "3 · Predicción inteligente",
                "4 · Centro de decisiones", "Calidad de datos"])

# ---------------------------------------------------------------- 1. resumen
with tabs[0]:
    r = resumen_ejecutivo(serie, mes_sel)
    c = st.columns(5)
    c[0].metric("Presupuesto inicial", millones(r["inicial"]))
    c[1].metric("Presupuesto definitivo", millones(r["definitivo"]),
                f"{millones(r['modificacion_neta'])} netos de modificaciones")
    c[2].metric("Recaudo acumulado", millones(r["recaudo_acumulado"]))
    c[3].metric("Ejecución", f"{r['ejecucion']:.1%}",
                f"{(r['ejecucion'] - r['ritmo_esperado']) * 100:+.1f} pp vs ritmo lineal ({r['ritmo_esperado']:.1%})")
    c[4].metric("Saldo por recaudar", millones(r["saldo"]))

    s = serie[serie.mes_idx <= mes_sel]
    fig = go.Figure()
    fig.add_bar(x=s.periodo.str.title(), y=s.recaudo_mes / 1e6, name="Recaudo del mes", marker_color="#2F6DB5")
    fig.add_scatter(x=s.periodo.str.title(), y=s.ejecucion * 100, name="Ejecución acumulada (%)",
                    yaxis="y2", mode="lines+markers", line=dict(color="#C0392B"))
    fig.add_scatter(x=s.periodo.str.title(), y=s.ritmo_esperado * 100, name="Ritmo lineal esperado (%)",
                    yaxis="y2", mode="lines", line=dict(color="#9AA0A6", dash="dash"))
    fig.update_layout(
        yaxis=dict(title="Millones COP"), yaxis2=dict(title="% del definitivo", overlaying="y", side="right"),
        legend=dict(orientation="h", y=-0.2), height=380, margin=dict(t=20))
    st.plotly_chart(fig, width="stretch")

    cat = sit.categoria.value_counts().reindex(CATEGORIAS).dropna().reset_index()
    cat.columns = ["categoría", "rubros"]
    cc = st.columns([1, 2])
    cc[0].subheader("Rubros por categoría")
    cc[0].dataframe(cat, hide_index=True, width="stretch")
    cc[1].info(
        f"**{(alertas.severidad == 'Alta').sum()} alertas de severidad alta** y "
        f"{len(alertas)} en total para {MESES[mes_sel - 1].title()}. Ver pestaña *Centro de decisiones*.\n\n"
        f"El análisis por rubro cubre {sit.definitivo.sum() / r['definitivo']:.0%} del presupuesto definitivo "
        "(rubros hoja con serie consistente entre meses).")

# ---------------------------------------------------------------- 2. ingresos
with tabs[1]:
    st.subheader("Ejecución por rubro")
    t = sit[["rubro", "descripcion", "definitivo", "total_recaudo", "ejecucion", "brecha_ritmo", "categoria"]].copy()
    fig = px.bar(t.sort_values("definitivo"), x="definitivo", y="descripcion", color="categoria",
                 color_discrete_map=COLORES, orientation="h", height=520,
                 labels={"definitivo": "Presupuesto definitivo (COP)", "descripcion": ""})
    fig.add_trace(go.Bar(x=t.sort_values("definitivo").total_recaudo, y=t.sort_values("definitivo").descripcion,
                         orientation="h", name="Recaudo acumulado", marker_color="rgba(0,0,0,0.35)",
                         width=0.35))
    fig.update_layout(barmode="overlay", legend=dict(orientation="h", y=-0.15))
    st.plotly_chart(fig, width="stretch")
    show = t.assign(
        definitivo=t.definitivo.map(millones), total_recaudo=t.total_recaudo.map(millones),
        ejecucion=t.ejecucion.map(lambda v: f"{v:.1%}" if np.isfinite(v) else "—"),
        brecha_ritmo=(t.brecha_ritmo * 100).map(lambda v: f"{v:+.1f} pp" if np.isfinite(v) else "—"))
    st.dataframe(show, hide_index=True, width="stretch")

    st.subheader("Evolución mensual por rubro")
    opciones = sit.sort_values("definitivo", ascending=False)
    elegidos = st.multiselect(
        "Rubros", opciones.rubro.tolist(), default=opciones.rubro.head(4).tolist(),
        format_func=lambda x: f"{x} · {opciones.set_index('rubro').descripcion[x]}")
    ev = panel[panel.rubro.isin(elegidos) & (panel.mes_idx <= mes_sel)]
    if len(ev):
        fig = px.line(ev, x=ev.periodo.str.title(), y="recaudo_mes", color="descripcion", markers=True,
                      labels={"x": "", "recaudo_mes": "Recaudo del mes (COP)"})
        fig.update_xaxes(categoryorder="array", categoryarray=[m.title() for m in MESES])
        st.plotly_chart(fig, width="stretch")

    st.subheader("Por fuente de financiación")
    st.caption("Disponible solo para enero, febrero, abril y mayo: marzo viene en estructura jerárquica sin fuente.")
    det = D["detalle"]
    meses_det = sorted(det.mes_idx[det.mes_idx <= mes_sel].unique())
    if meses_det:
        m_f = st.selectbox("Mes", meses_det, index=len(meses_det) - 1, format_func=lambda i: MESES[i - 1].title())
        f = (det[det.mes_idx == m_f].groupby("nombre_fuente")[["definitivo", "total_recaudo"]].sum()
             .assign(ejecucion=lambda x: x.total_recaudo / x.definitivo).sort_values("definitivo", ascending=False)
             .reset_index().head(15))
        fig = px.bar(f, x="ejecucion", y="nombre_fuente", orientation="h", height=450,
                     labels={"ejecucion": "Ejecución", "nombre_fuente": ""}, text=f.ejecucion.map("{:.0%}".format))
        fig.update_layout(yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- 3. predicción
with tabs[2]:
    st.subheader("Laboratorio de modelos")
    st.warning(
        "**Lectura honesta de los resultados.** Con solo 5 meses de datos (3–4 meses de entrenamiento), los modelos "
        "de ML **no superan de forma clara** la referencia simple de «ritmo histórico» "
        "(promedio mensual acumulado del rubro). Las estimaciones son exploratorias; la validación debe repetirse "
        "al cargar más meses y, sobre todo, otras vigencias.")
    st.caption("Validación expansiva: se entrena con los meses anteriores y se evalúa en el siguiente (marzo, abril y mayo). "
               "Variable objetivo: recaudo del mes por rubro hoja. Sin TOTAL RECAUDO ni RECAUDO MES como predictores.")
    vt = tabla_modelos.copy()
    st.dataframe(
        vt.assign(MAE=vt.MAE.map(millones), RMSE=vt.RMSE.map(millones),
                  R2=vt.R2.map("{:.2f}".format), WAPE=vt.WAPE.map("{:.0%}".format),
                  MAE_log=vt.MAE_log.map("{:.2f}".format)),
        hide_index=True, width="stretch")
    st.caption("WAPE = error absoluto total / recaudo real total (robusto a ceros, a diferencia de MAPE). "
               "MAE_log = error medio en escala logarítmica, que pondera por igual rubros grandes y pequeños.")

    col = st.columns(2)
    with col[0]:
        st.markdown("**Real vs. estimado (fuera de muestra)**")
        o = oof.copy()
        o["real"], o["estimado"] = o.recaudo_mes, o[modelo_nombre]
        fig = px.scatter(o, x="real", y="estimado", color=o.mes_idx.map(lambda i: MESES[i - 1].title()),
                         log_x=True, log_y=True, hover_data=["rubro"])
        lim = [max(o.real[o.real > 0].min(), 1), o.real.max()]
        fig.add_trace(go.Scatter(x=lim, y=lim, mode="lines", line=dict(dash="dash", color="gray"), name="Ideal"))
        st.plotly_chart(fig, width="stretch")
    with col[1]:
        if modelo_nombre in ("Regresión lineal múltiple", "Ridge", "Lasso"):
            st.markdown(f"**Coeficientes estandarizados — {modelo_nombre}**")
            st.dataframe(coeficientes(modelo).head(12), hide_index=True, width="stretch")
            st.caption("Los coeficientes de las categorías de grupo son inestables con tan pocas observaciones.")
        else:
            imp = pd.Series(modelo.named_steps["m"].feature_importances_,
                            index=modelo.named_steps["pre"].get_feature_names_out()).sort_values(ascending=False).head(10)
            st.markdown("**Importancia de variables — Random Forest**")
            st.bar_chart(imp)

    if pred is not None:
        st.subheader(f"Estimación de recaudo para {MESES[min(mes_sel, 11)].title()} ({modelo_nombre})")
        p = pred.assign(definitivo=pred.definitivo.map(millones), total_recaudo=pred.total_recaudo.map(millones),
                        recaudo_mes_estimado=pred.recaudo_mes_estimado.map(millones))
        st.dataframe(p.drop(columns="mes_estimado"), hide_index=True, width="stretch")

# ---------------------------------------------------------------- 4. decisiones
with tabs[3]:
    st.subheader(f"Alertas — {MESES[mes_sel - 1].title()}")
    sev = st.multiselect("Severidad", ["Alta", "Media", "Baja"], default=["Alta", "Media"])
    a = alertas[alertas.severidad.isin(sev)]
    if len(a):
        st.dataframe(
            a.assign(monto_referencia=a.monto_referencia.map(millones)),
            hide_index=True, width="stretch",
            column_config={"mensaje": st.column_config.TextColumn(width="large")})
    else:
        st.success("Sin alertas con los filtros actuales.")
    st.caption("Las reglas y umbrales son criterios de diseño ajustables en la barra lateral. Una alerta es un "
               "motivo para revisar, no un juicio: rubros como regalías, transferencias o contribuciones pueden "
               "recaudarse por calendario propio.")

    st.subheader("Escenarios de cierre de vigencia")
    st.caption("Acumulado + meses restantes × ritmo. No incorporan estacionalidad: úselos como rango indicativo.")
    cols_c = [c for c in proy.columns if c.startswith("cierre_") and not c.endswith("_pct")]
    nombres = {"cierre_ritmo_acumulado": "Ritmo acumulado", "cierre_ritmo_reciente": "Ritmo últimos 2 meses",
               "cierre_modelo_ml": f"Modelo ML ({modelo_nombre})"}
    tot = pd.DataFrame({nombres[c]: [proy[c].sum()] for c in cols_c}).T.reset_index()
    tot.columns = ["escenario", "cierre"]
    tot["% del definitivo (rubros analizados)"] = tot.cierre / proy.definitivo.sum()
    cA, cB = st.columns([1, 2])
    cA.dataframe(tot.assign(cierre=tot.cierre.map(millones),
                            **{"% del definitivo (rubros analizados)": tot["% del definitivo (rubros analizados)"].map("{:.0%}".format)}),
                 hide_index=True, width="stretch")
    rubro_sel = cB.selectbox("Detalle por rubro", proy.sort_values("definitivo", ascending=False).rubro,
                             format_func=lambda x: f"{x} · {proy.set_index('rubro').descripcion[x]}")
    fila = proy.set_index("rubro").loc[rubro_sel]
    vals = {"Recaudo acumulado": fila.recaudo_acumulado, "Definitivo": fila.definitivo,
            **{nombres[c]: fila[c] for c in cols_c}}
    fig = px.bar(x=list(vals), y=[v / 1e6 for v in vals.values()], labels={"x": "", "y": "Millones COP"})
    cB.plotly_chart(fig, width="stretch")

    st.subheader("Simulador simple")
    mult = st.slider("¿Qué pasa si el recaudo mensual restante es … del ritmo acumulado?", 0.5, 1.5, 1.0, 0.05)
    cierre_sim = (sit.total_recaudo + (12 - mes_sel) * (sit.total_recaudo / mes_sel) * mult).sum()
    st.metric("Cierre estimado (rubros analizados)", millones(cierre_sim),
              f"{cierre_sim / sit.definitivo.sum():.0%} del definitivo")

# ---------------------------------------------------------------- calidad
with tabs[4]:
    st.subheader("Chequeos contables")
    st.dataframe(D["calidad"], hide_index=True, width="stretch")
    inc = D["crudo"][D["crudo"].incoherente_recaudo][
        ["periodo", "rubro", "descripcion", "recaudo_anterior", "recaudo_mes", "total_recaudo"]]
    st.markdown(f"**{len(inc)} filas** con TOTAL RECAUDO ≠ RECAUDO ANTERIOR + RECAUDO MES:")
    st.dataframe(inc, hide_index=True, width="stretch")
    st.markdown(
        "**Decisiones de tratamiento**\n"
        "- Marzo viene como jerarquía (1, 1.1, 1.1.01…) sin fuente: sumar sus filas duplicaría valores. "
        "El total consolidado es la fila de rubro `1`.\n"
        "- Rubros que en marzo son «padres» de otros se excluyen del panel (cambian de significado entre meses).\n"
        "- Traslados positivos/negativos vienen en cero: no se usan.\n"
        "- Cobertura del panel por rubro: "
        f"{panel[panel.mes_idx == ultimo_mes].definitivo.sum() / serie[serie.mes_idx == ultimo_mes].definitivo.iloc[0]:.0%} "
        "del definitivo del último mes.")
    st.dataframe(serie, hide_index=True, width="stretch")
