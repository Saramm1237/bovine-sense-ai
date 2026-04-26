"""
Bovine Sense AI — Aplicación principal
Dashboard de monitoreo bovino con detección de celo y enfermedad
mediante Machine Learning + Gemelo Digital 3D.
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import os

from digital_twin import render_digital_twin

# ==================== CONFIGURACIÓN DE PÁGINA ====================
st.set_page_config(
    page_title="Bovine Sense AI",
    page_icon="🐄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Estilos personalizados
st.markdown(
    """
<style>
  .main { padding-top: 1rem; }
  .alert-box {
    padding: 14px 18px; border-radius: 10px; margin: 8px 0;
    border-left: 5px solid; font-size: 14px;
  }
  .alert-celo    { background: #fef2f4; border-color: #e11d48; color: #881337; }
  .alert-enferma { background: #fff7ed; border-color: #ea580c; color: #7c2d12; }
  .alert-normal  { background: #f0fdf4; border-color: #16a34a; color: #14532d; }
  .stMetric { background: #f8fafc; padding: 12px; border-radius: 8px; }
  div[data-testid="stMetricValue"] { font-size: 1.6rem; }
  h1 { color: #0f172a; }
  h2, h3 { color: #1e293b; }
</style>
""",
    unsafe_allow_html=True,
)

FEATURES = [
    "pasos_min", "rumia_min_h", "tiempo_echada_h",
    "temp_corporal", "monta_freq", "ingesta_kg", "freq_cardiaca",
]

# ==================== CARGA DE DATOS Y MODELO ====================
@st.cache_data
def cargar_datos():
    df = pd.read_csv("data/lecturas_bovinas.csv", parse_dates=["timestamp"])
    return df

@st.cache_resource
def cargar_modelo():
    modelo = joblib.load("models/modelo_bovino.pkl")
    encoder = joblib.load("models/encoder.pkl")
    return modelo, encoder

# Verificar que los archivos existan
if not os.path.exists("data/lecturas_bovinas.csv"):
    st.error("⚠ No se encontraron los datos. Ejecuta primero: `python data_generator.py`")
    st.stop()
if not os.path.exists("models/modelo_bovino.pkl"):
    st.error("⚠ No se encontró el modelo. Ejecuta primero: `python ml_model.py`")
    st.stop()

df = cargar_datos()
modelo, encoder = cargar_modelo()

# ==================== SIDEBAR ====================
with st.sidebar:
    st.title("🐄 Bovine Sense AI")
    st.caption("Monitoreo inteligente de ganado")
    st.divider()

    seccion = st.radio(
        "Navegación",
        ["📊 Dashboard general", "🐮 Análisis individual", "🧬 Gemelo Digital 3D", "🚨 Alertas activas"],
        label_visibility="collapsed",
    )

    st.divider()
    st.markdown("**Información del modelo**")
    st.caption("Random Forest · 200 árboles")
    st.caption(f"Vacas monitoreadas: **{df['cow_id'].nunique()}**")
    st.caption(f"Lecturas totales: **{len(df):,}**")
    ult = df["timestamp"].max()
    st.caption(f"Última lectura: {ult.strftime('%d/%m/%Y %H:%M')}")

# ==================== FUNCIÓN DE PREDICCIÓN ====================
def predecir_estado(features_dict):
    X = pd.DataFrame([features_dict])[FEATURES]
    pred = modelo.predict(X)[0]
    proba = modelo.predict_proba(X)[0]
    return {
        "estado": encoder.inverse_transform([pred])[0],
        "confianza": float(proba.max()),
        "proba_dict": {c: float(p) for c, p in zip(encoder.classes_, proba)},
    }

def predecir_lote(df_subset):
    X = df_subset[FEATURES]
    preds = modelo.predict(X)
    probas = modelo.predict_proba(X)
    df_subset = df_subset.copy()
    df_subset["pred_estado"] = encoder.inverse_transform(preds)
    df_subset["confianza"] = probas.max(axis=1)
    return df_subset

# ==================== SECCIÓN: DASHBOARD GENERAL ====================
if seccion == "📊 Dashboard general":
    st.title("Dashboard de monitoreo")
    st.caption("Vista global del rebaño en las últimas 24 horas")

    # Últimas 24 h
    ultimas_24h = df[df["timestamp"] >= df["timestamp"].max() - timedelta(hours=24)].copy()
    ultimas_24h = predecir_lote(ultimas_24h)

    # Estado más reciente por vaca
    ultimo_por_vaca = (
        ultimas_24h.sort_values("timestamp")
        .groupby("cow_id")
        .tail(1)
        .copy()
    )

    # KPIs principales
    n_total = ultimo_por_vaca["cow_id"].nunique()
    n_celo = (ultimo_por_vaca["pred_estado"] == "CELO").sum()
    n_enf = (ultimo_por_vaca["pred_estado"] == "ENFERMA").sum()
    n_normal = (ultimo_por_vaca["pred_estado"] == "NORMAL").sum()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("🐄 Total monitoreadas", n_total)
    c2.metric("✓ Estado normal", n_normal, delta=f"{n_normal/n_total*100:.0f}%")
    c3.metric("♥ En celo", n_celo, delta="Atención" if n_celo > 0 else None,
              delta_color="off" if n_celo == 0 else "normal")
    c4.metric("⚠ Posible enfermedad", n_enf,
              delta="Urgente" if n_enf > 0 else None,
              delta_color="off" if n_enf == 0 else "inverse")

    st.divider()

    # Distribución de estados
    col_a, col_b = st.columns([1, 1.3])

    with col_a:
        st.subheader("Distribución actual")
        conteo = ultimo_por_vaca["pred_estado"].value_counts().reset_index()
        conteo.columns = ["Estado", "Cantidad"]
        color_map = {"NORMAL": "#16a34a", "CELO": "#e11d48", "ENFERMA": "#ea580c"}
        fig = px.pie(conteo, values="Cantidad", names="Estado",
                     color="Estado", color_discrete_map=color_map, hole=0.5)
        fig.update_traces(textinfo="value+percent", textfont_size=14)
        fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10),
                          showlegend=True, legend=dict(orientation="h", y=-0.05))
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        st.subheader("Actividad media por hora (últimas 24 h)")
        hourly = ultimas_24h.groupby(ultimas_24h["timestamp"].dt.hour).agg(
            pasos=("pasos_min", "mean"),
            rumia=("rumia_min_h", "mean"),
        ).reset_index()
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=hourly["timestamp"], y=hourly["pasos"],
                                   name="Pasos/min", mode="lines+markers",
                                   line=dict(color="#2563eb", width=2)))
        fig2.add_trace(go.Scatter(x=hourly["timestamp"], y=hourly["rumia"],
                                   name="Rumia (min/h)", mode="lines+markers",
                                   line=dict(color="#16a34a", width=2)))
        fig2.update_layout(
            height=320, margin=dict(l=10, r=10, t=10, b=10),
            xaxis_title="Hora del día", yaxis_title="Promedio del rebaño",
            legend=dict(orientation="h", y=1.1),
        )
        st.plotly_chart(fig2, use_container_width=True)

    st.divider()

    # Tabla de estados por vaca
    st.subheader("Estado actual de cada vaca")
    tabla = ultimo_por_vaca[[
        "cow_id", "pred_estado", "confianza",
        "pasos_min", "temp_corporal", "freq_cardiaca", "timestamp"
    ]].copy()
    tabla["confianza"] = (tabla["confianza"] * 100).round(1).astype(str) + "%"
    tabla["pasos_min"] = tabla["pasos_min"].round(1)
    tabla["temp_corporal"] = tabla["temp_corporal"].round(2)
    tabla["freq_cardiaca"] = tabla["freq_cardiaca"].round(0)
    tabla.columns = ["ID", "Estado", "Confianza", "Pasos/min", "Temp. (°C)", "FC (lpm)", "Última lectura"]

    def color_estado(val):
        if val == "CELO": return "background-color: #fee2e2; color: #991b1b; font-weight: 600"
        if val == "ENFERMA": return "background-color: #ffedd5; color: #9a3412; font-weight: 600"
        if val == "NORMAL": return "background-color: #dcfce7; color: #14532d"
        return ""
    st.dataframe(
        tabla.style.map(color_estado, subset=["Estado"]),
        use_container_width=True, hide_index=True,
    )

# ==================== SECCIÓN: ANÁLISIS INDIVIDUAL ====================
elif seccion == "🐮 Análisis individual":
    st.title("Análisis individual")
    cow_id = st.selectbox("Selecciona una vaca", sorted(df["cow_id"].unique()))

    df_cow = df[df["cow_id"] == cow_id].sort_values("timestamp").copy()
    df_cow = predecir_lote(df_cow)
    ultima = df_cow.iloc[-1]

    # Header con estado actual
    estado_actual = ultima["pred_estado"]
    conf_actual = ultima["confianza"]

    cls_alerta = {
        "NORMAL": "alert-normal",
        "CELO": "alert-celo",
        "ENFERMA": "alert-enferma",
    }[estado_actual]
    icono = {"NORMAL": "✓", "CELO": "♥", "ENFERMA": "⚠"}[estado_actual]
    msg = {
        "NORMAL": "Comportamiento normal. Sin anomalías detectadas.",
        "CELO": "Posible celo detectado. Considere inseminación.",
        "ENFERMA": "Anomalías compatibles con enfermedad. Revisión veterinaria recomendada.",
    }[estado_actual]

    st.markdown(
        f'<div class="alert-box {cls_alerta}"><b>{icono} {cow_id} — {estado_actual}</b> '
        f'(confianza {conf_actual*100:.1f}%)<br>{msg}</div>',
        unsafe_allow_html=True,
    )

    # Métricas actuales
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Pasos/min", f"{ultima['pasos_min']:.1f}")
    c2.metric("Temp. corporal", f"{ultima['temp_corporal']:.2f}°C")
    c3.metric("Frec. cardíaca", f"{ultima['freq_cardiaca']:.0f} lpm")
    c4.metric("Rumia (min/h)", f"{ultima['rumia_min_h']:.1f}")

    st.divider()

    # Histórico
    st.subheader("Historial de actividad (últimos 7 días)")
    hace_7d = df_cow["timestamp"].max() - timedelta(days=7)
    df_7d = df_cow[df_cow["timestamp"] >= hace_7d]

    metric_choice = st.multiselect(
        "Variables a graficar",
        ["pasos_min", "rumia_min_h", "temp_corporal", "freq_cardiaca", "tiempo_echada_h", "ingesta_kg"],
        default=["pasos_min", "rumia_min_h"],
    )

    if metric_choice:
        fig = go.Figure()
        colors = ["#2563eb", "#16a34a", "#dc2626", "#9333ea", "#ea580c", "#0891b2"]
        for i, m in enumerate(metric_choice):
            fig.add_trace(go.Scatter(
                x=df_7d["timestamp"], y=df_7d[m],
                name=m, mode="lines",
                line=dict(color=colors[i % len(colors)], width=1.8),
            ))
        # Marcar episodios de celo/enfermedad
        for estado, color in [("CELO", "rgba(225,29,72,0.15)"), ("ENFERMA", "rgba(234,88,12,0.15)")]:
            episodios = df_7d[df_7d["pred_estado"] == estado]
            for _, row in episodios.iterrows():
                fig.add_vrect(x0=row["timestamp"], x1=row["timestamp"] + timedelta(hours=1),
                              fillcolor=color, line_width=0)
        fig.update_layout(height=400, margin=dict(l=10, r=10, t=10, b=10),
                          xaxis_title="Fecha", legend=dict(orientation="h", y=1.1))
        st.plotly_chart(fig, use_container_width=True)

    # Distribución de estados de esta vaca
    st.subheader("Distribución de estados (histórico completo)")
    estados_hist = df_cow["pred_estado"].value_counts()
    c1, c2, c3 = st.columns(3)
    c1.metric("Horas en NORMAL", int(estados_hist.get("NORMAL", 0)))
    c2.metric("Horas en CELO", int(estados_hist.get("CELO", 0)))
    c3.metric("Horas con anomalía", int(estados_hist.get("ENFERMA", 0)))

# ==================== SECCIÓN: GEMELO DIGITAL ====================
elif seccion == "🧬 Gemelo Digital 3D":
    st.title("Gemelo Digital 3D")
    st.caption("Representación virtual interactiva del comportamiento de la vaca seleccionada")

    cow_id = st.selectbox("Selecciona una vaca", sorted(df["cow_id"].unique()), key="twin_cow")

    df_cow = df[df["cow_id"] == cow_id].sort_values("timestamp")
    ultima = df_cow.iloc[-1]
    pred = predecir_estado(ultima[FEATURES].to_dict())

    # Renderizar el modelo 3D
    metricas = {
        "pasos_min": float(ultima["pasos_min"]),
        "temp_corporal": float(ultima["temp_corporal"]),
        "freq_cardiaca": float(ultima["freq_cardiaca"]),
    }
    render_digital_twin(pred["estado"], cow_id, metricas, height=520)

    st.divider()

    # Panel de probabilidades del modelo
    st.subheader("Análisis del modelo")
    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("**Probabilidades por clase**")
        proba_df = pd.DataFrame([
            {"Estado": k, "Probabilidad": v}
            for k, v in pred["proba_dict"].items()
        ])
        color_map = {"NORMAL": "#16a34a", "CELO": "#e11d48", "ENFERMA": "#ea580c"}
        fig = px.bar(proba_df, x="Estado", y="Probabilidad", color="Estado",
                     color_discrete_map=color_map, text_auto=".1%")
        fig.update_layout(height=280, showlegend=False,
                          margin=dict(l=10, r=10, t=10, b=10), yaxis_tickformat=".0%")
        fig.update_traces(textposition="outside")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("**Lecturas del sensor (tiempo real)**")
        lecturas = {
            "Pasos / min": f"{ultima['pasos_min']:.1f}",
            "Rumia (min/h)": f"{ultima['rumia_min_h']:.1f}",
            "Tiempo echada (h)": f"{ultima['tiempo_echada_h']:.1f}",
            "Temperatura corporal": f"{ultima['temp_corporal']:.2f} °C",
            "Frec. de monta": f"{ultima['monta_freq']:.2f}",
            "Ingesta MS": f"{ultima['ingesta_kg']:.1f} kg",
            "Frec. cardíaca": f"{ultima['freq_cardiaca']:.0f} lpm",
        }
        for k, v in lecturas.items():
            st.markdown(f"<div style='display:flex;justify-content:space-between;padding:6px 12px;background:#f8fafc;border-radius:6px;margin:4px 0;'><span style='color:#64748b'>{k}</span><b>{v}</b></div>", unsafe_allow_html=True)

    # Explicación interpretativa
    st.divider()
    st.subheader("Interpretación")
    if pred["estado"] == "CELO":
        st.info(
            "**♥ Signos compatibles con celo:** aumento marcado de actividad (pasos/min), "
            "disminución de rumia y tiempo de descanso, frecuencia de monta elevada. "
            "Ventana óptima de inseminación: próximas 12-18 horas."
        )
    elif pred["estado"] == "ENFERMA":
        st.warning(
            "**⚠ Signos compatibles con patología:** apatía (pocos pasos), tiempo prolongado echada, "
            "temperatura elevada, taquicardia y disminución de la ingesta. "
            "Se recomienda evaluación veterinaria."
        )
    else:
        st.success(
            "**✓ Patrón conductual normal:** la vaca presenta indicadores dentro de los rangos "
            "fisiológicos esperados para una hembra adulta sana en producción."
        )

# ==================== SECCIÓN: ALERTAS ACTIVAS ====================
elif seccion == "🚨 Alertas activas":
    st.title("Sistema de alertas")
    st.caption("Vacas que requieren atención según el modelo")

    # Predecir en las últimas 12 horas
    hace_12h = df["timestamp"].max() - timedelta(hours=12)
    recientes = df[df["timestamp"] >= hace_12h].copy()
    recientes = predecir_lote(recientes)

    # Alertas: tomar último estado por vaca
    ultimo = recientes.sort_values("timestamp").groupby("cow_id").tail(1)
    alertas = ultimo[ultimo["pred_estado"] != "NORMAL"].sort_values("confianza", ascending=False)

    if len(alertas) == 0:
        st.success("✓ Sin alertas activas. Todas las vacas presentan comportamiento normal.")
    else:
        st.markdown(f"**{len(alertas)} alerta(s) activa(s)** en las últimas 12 horas")

        for _, row in alertas.iterrows():
            cls = "alert-celo" if row["pred_estado"] == "CELO" else "alert-enferma"
            icono = "♥" if row["pred_estado"] == "CELO" else "⚠"
            accion = (
                "Programar inseminación en las próximas 12-18h"
                if row["pred_estado"] == "CELO"
                else "Revisión veterinaria urgente"
            )
            st.markdown(
                f"""
<div class="alert-box {cls}">
  <b>{icono} {row['cow_id']} — {row['pred_estado']}</b> · Confianza {row['confianza']*100:.1f}%<br>
  <small>Detectado: {row['timestamp'].strftime('%d/%m/%Y %H:%M')}</small><br>
  Pasos/min: <b>{row['pasos_min']:.1f}</b> · Temp: <b>{row['temp_corporal']:.2f}°C</b> ·
  FC: <b>{row['freq_cardiaca']:.0f} lpm</b> · Rumia: <b>{row['rumia_min_h']:.1f} min/h</b><br>
  <i>→ Acción recomendada: {accion}</i>
</div>
""",
                unsafe_allow_html=True,
            )
