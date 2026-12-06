from pathlib import Path

import numpy as np
import pytest

from src.data import cargar_todo
from src.decisions import Umbrales, clasificar, generar_alertas, proyecciones_cierre
from src.models import (NUMERICAS, CATEGORICAS, construir_features, entrenar_final,
                        estimar_siguiente_mes, validacion_expansiva)

RUTA = Path(__file__).parent.parent / "data" / "raw" / "ejecucion_ingresos_restrepo_2026.csv"


@pytest.fixture(scope="module")
def D():
    return cargar_todo(RUTA)


def test_forma_y_montos_numericos(D):
    assert D["crudo"].shape[0] == 454
    assert D["crudo"][["inicial", "definitivo", "total_recaudo"]].notna().all().all()


def test_identidad_presupuestal(D):
    c = D["crudo"]
    assert np.allclose(c.definitivo, c.inicial + c.adicion - c.rebaja)


def test_detalle_suma_el_total_sin_doble_conteo(D):
    s = D["serie"].set_index("periodo")
    det = D["detalle"].groupby("periodo")[["inicial", "total_recaudo"]].sum()
    for mes in det.index:
        assert det.loc[mes, "inicial"] == s.loc["MARZO", "inicial"]
        assert det.loc[mes, "total_recaudo"] == s.loc[mes, "total_recaudo"]


def test_acumulados_encadenan_entre_meses(D):
    s = D["serie"].sort_values("mes_idx")
    # recaudo anterior de cada mes ≈ total del mes previo (tolerancia por 4 filas incoherentes)
    prev = s.total_recaudo.shift(1)
    ok = np.isclose(s.recaudo_anterior[1:], prev[1:], rtol=1e-4)
    assert ok.all()


def test_panel_sin_duplicados_y_consistente(D):
    p = D["panel"]
    assert not p.duplicated(["rubro", "mes_idx"]).any()
    assert (p.consistente == 0).sum() == 0


def test_features_no_incluyen_variables_del_objetivo():
    prohibidas = {"recaudo_mes", "total_recaudo", "saldo_por_recaudar", "y"}
    assert prohibidas.isdisjoint(set(NUMERICAS + CATEGORICAS))


def test_validacion_es_temporal(D):
    f = construir_features(D["panel"])
    tabla, oof = validacion_expansiva(f)
    assert set(oof.mes_idx) == {3, 4, 5}
    assert (tabla.MAE > 0).all()


def test_estimacion_y_alertas(D):
    f = construir_features(D["panel"])
    m = entrenar_final(f, "Random Forest")
    pred = estimar_siguiente_mes(D["panel"], m)
    assert (pred.recaudo_mes_estimado >= 0).all()
    assert (pred.recaudo_mes_estimado <= pred.definitivo).all()
    proy = proyecciones_cierre(D["panel"], 5, pred)
    al = generar_alertas(D["panel"], 5, Umbrales(), proy)
    assert {"rubro", "severidad", "mensaje"} <= set(al.columns)


def test_clasificacion():
    u = Umbrales()
    assert clasificar(0.10, 5, u) == "Atención prioritaria"
    assert clasificar(0.42, 5, u) == "En ritmo"
    assert clasificar(1.05, 5, u) == "Recaudo excedente"
