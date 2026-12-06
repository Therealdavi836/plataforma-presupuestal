# Plataforma de inteligencia presupuestal de ingresos

Prototipo híbrido de **Machine Learning + apoyo a la decisión** sobre la ejecución presupuestal de
ingresos de la Alcaldía de Restrepo (Valle del Cauca), vigencia 2026. Datos: Portal Nacional de
Datos Abiertos (CC BY-ND 4.0).

## Ejecutar

```bash
# Local
pip install -r requirements.txt
streamlit run app.py          # http://localhost:8501
pytest -q                     # 9 pruebas

# Docker
docker compose up --build
```

Para actualizar los datos, reemplaza `data/raw/ejecucion_ingresos_restrepo_2026.csv` por la nueva
descarga (mismas columnas) y recarga la página.

## Estructura

```
app.py              Tablero Streamlit (5 pestañas)
src/data.py         Carga, limpieza, chequeos contables, panel rubro × mes
src/models.py       Regresión múltiple, Ridge, Lasso, Random Forest + validación temporal
src/decisions.py    Clasificación de ejecución, escenarios de cierre, alertas
tests/              Pruebas del pipeline
```

## Qué se encontró en los datos (y cómo se trata)

| Hallazgo | Tratamiento |
|---|---|
| Marzo viene como **jerarquía** (1, 1.1, 1.1.01…) sin FUENTE; sumarla duplicaría valores | Solo se usa su fila consolidada `1` y sus rubros hoja |
| Ene/feb/abr/may sí vienen por línea; sumadas reproducen exacto el total (sin doble conteo) | Se usan como detalle |
| Rubros que en marzo son «padres» pero en otros meses son líneas residuales | Se excluyen del panel (cambian de significado) |
| Un código repetido en marzo (padre «Calidad» + hijo) | Se conserva la fila padre, equivalente a la suma de líneas del detalle |
| Traslados positivos/negativos todos en cero | No se usan |
| 4 filas con TOTAL ≠ ANTERIOR + MES | Se marcan (`incoherente_recaudo`) y se muestran en *Calidad de datos* |
| Tildes perdidas en el CSV fuente («Participaci n») | Reparación explícita de patrones conocidos; algunas descripciones vienen truncadas en origen |

El panel final cubre 19 rubros hoja (~64 % del presupuesto definitivo) con **0 filas inconsistentes**
entre meses.

## Modelos

- **Objetivo:** recaudo del mes por rubro (escala log1p), enero excluido por no tener historia.
- **Predictores (solo información previa al mes):** definitivo, recaudo anterior, ritmo histórico del
  rubro, ejecución previa, modificación presupuestal relativa, mes y grupo presupuestal.
  `TOTAL RECAUDO` y `RECAUDO MES` nunca entran como predictores (evita fuga de información).
- **Validación:** expansiva en el tiempo (entrena con meses < t, prueba en t; marzo, abril y mayo).
- **Referencia sin ML:** «ritmo histórico» (promedio mensual acumulado del rubro).

### Resultado actual (honesto)

| Modelo | WAPE | R² | MAE (log) |
|---|---|---|---|
| Ritmo histórico (referencia) | 82 % | −0,25 | **3,32** |
| Random Forest | **78 %** | 0,11 | 4,21 |
| Ridge | 90 % | −1,61 | 4,97 |
| Lasso | 163 % | −4,35 | 5,04 |
| Regresión lineal múltiple | 409 % | −41,1 | 4,78 |

Con 3–4 meses de entrenamiento y ~19 rubros, **ningún modelo supera claramente la referencia simple**.
La regresión lineal múltiple es inestable (pocas observaciones, mucha heterogeneidad entre rubros). Esto
es un resultado, no un error: el tablero lo muestra de frente. Para que el ML aporte hace falta más
historia (otros meses y, sobre todo, otras vigencias con el mismo formato).

## Motor de decisiones

- **Clasificación de ejecución relativa al ritmo lineal** (mes/12): atención prioritaria, seguimiento,
  en ritmo, por encima del ritmo, recaudo excedente. Umbrales ajustables; son criterios de diseño,
  no oficiales.
- **Escenarios de cierre:** ritmo acumulado, ritmo de los últimos 2 meses y modelo ML. No incluyen
  estacionalidad (p. ej. predial concentrado en el primer semestre): son un rango indicativo, no un
  pronóstico.
- **Alertas** con la regla que las activó y el monto de referencia. Una alerta es motivo de revisión,
  no un juicio (regalías, transferencias y contribuciones pueden tener calendario propio).

## Próximos pasos sugeridos

1. Cargar vigencias anteriores del mismo conjunto de datos para poder medir estacionalidad.
2. Cuando haya historia: modelos por grupo de rubro y pronóstico de cierre validado.
3. Pasar la lectura a base de datos (Postgres) y automatizar la ingesta mensual.
4. Agregar SHAP si se incorporan modelos más complejos.
