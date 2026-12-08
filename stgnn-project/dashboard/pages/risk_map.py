"""
Risk Map Page — Pollution Risk Assessment
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from dashboard.components.maps import build_risk_map, build_stgnn_graph_map
from utils.config import CITIES, AQI_COLORS


def show(df, forecast_df):
    st.markdown("""
    <h2 style='color:#00d4ff;margin-bottom:4px;'>⚠️ Pollution Risk Map</h2>
    <p style='color:#94a3b8;margin-top:0;'>Geospatial risk assessment and STGNN-based danger classification</p>
    """, unsafe_allow_html=True)

    st.divider()

    col1, col2 = st.columns(2)
    with col1:
        map_mode = st.radio("Map Mode", ["Historical", "Forecast 2027"], horizontal=True, key='risk_mode')
    with col2:
        selected_year = None
        if map_mode == "Historical":
            selected_year = st.selectbox(
                "Year",
                sorted(df['Year'].unique().tolist()),
                index=len(df['Year'].unique())-1,
                key='risk_year'
            )

    mode = 'historical' if map_mode == "Historical" else 'forecast'

    with st.spinner("Rendering risk map..."):
        if mode == 'historical':
            risk_fig = build_risk_map(df[df['Year'] == selected_year] if selected_year else df, mode='historical')
        else:
            risk_fig = build_risk_map(df, forecast_df, mode='forecast')

    st.plotly_chart(risk_fig, use_container_width=True)

    st.divider()

    # === Danger Classification Table ===
    st.markdown("### 🚨 City Danger Classification")

    if mode == 'historical':
        sub = df[df['Year'] == selected_year] if selected_year else df
        year_label = str(selected_year) if selected_year else "All Years"
    else:
        sub = forecast_df[forecast_df['Date'].dt.year == 2027] if not forecast_df.empty else df
        year_label = "2027 (Forecast)"

    city_stats = sub.groupby('City').agg(
        Avg_AQI=('AQI', 'mean'),
        Max_AQI=('AQI', 'max'),
        Good_Days=('AQI_Bucket', lambda x: (x == 'Good').sum()),
        Moderate_Days=('AQI_Bucket', lambda x: (x == 'Moderate').sum()),
        Poor_Days=('AQI_Bucket', lambda x: (x == 'Poor').sum()),
        Very_Poor_Days=('AQI_Bucket', lambda x: (x == 'Very Poor').sum()),
        Severe_Days=('AQI_Bucket', lambda x: (x == 'Severe').sum()),
    ).round(1).sort_values('Avg_AQI', ascending=False)

    def risk_label(avg_aqi):
        if avg_aqi <= 50:   return '🟢 Safe'
        if avg_aqi <= 100:  return '🟡 Acceptable'
        if avg_aqi <= 200:  return '🟠 Moderate Risk'
        if avg_aqi <= 300:  return '🔴 High Risk'
        if avg_aqi <= 400:  return '🔴 Very High Risk'
        return '🟣 Dangerous'

    city_stats['Risk Level'] = city_stats['Avg_AQI'].apply(risk_label)
    city_stats = city_stats[['Avg_AQI', 'Max_AQI', 'Risk Level', 'Severe_Days', 'Very_Poor_Days', 'Poor_Days', 'Good_Days']]

    st.markdown(f"**Year: {year_label}** — Cities ranked by pollution severity")
    st.dataframe(
        city_stats.style.background_gradient(cmap='RdYlGn_r', subset=['Avg_AQI', 'Severe_Days']),
        use_container_width=True,
        height=500,
    )

    st.divider()

    # === Alert Summary ===
    st.markdown("### 🚦 Risk Alert Summary")
    cols = st.columns(3)
    dangerous_cities = city_stats[city_stats['Avg_AQI'] > 300].index.tolist()
    moderate_cities  = city_stats[(city_stats['Avg_AQI'] > 100) & (city_stats['Avg_AQI'] <= 300)].index.tolist()
    safe_cities      = city_stats[city_stats['Avg_AQI'] <= 100].index.tolist()

    with cols[0]:
        st.error(f"🔴 **High/Very High Risk** ({len(dangerous_cities)} cities)\n\n" + "\n".join(f"• {c}" for c in dangerous_cities))
    with cols[1]:
        st.warning(f"🟠 **Moderate Risk** ({len(moderate_cities)} cities)\n\n" + "\n".join(f"• {c}" for c in moderate_cities))
    with cols[2]:
        st.success(f"🟢 **Low Risk / Safe** ({len(safe_cities)} cities)\n\n" + "\n".join(f"• {c}" for c in safe_cities))
