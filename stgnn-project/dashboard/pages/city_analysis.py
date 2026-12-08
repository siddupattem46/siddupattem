"""
City Analysis Page
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from dashboard.components.charts import (
    aqi_distribution_pie, monthly_heatmap, pollutant_radar, trend_chart
)
from dashboard.components.metrics import danger_alert, aqi_badge
from utils.config import CITIES, POLLUTANTS, AQI_COLORS


def show(df, forecast_df):
    st.markdown("""
    <h2 style='color:#00d4ff;margin-bottom:4px;'>🏙️ City-Level Analysis</h2>
    <p style='color:#94a3b8;margin-top:0;'>Deep-dive into individual city air quality patterns</p>
    """, unsafe_allow_html=True)

    st.divider()

    col_city, col_compare = st.columns([2, 1])
    with col_city:
        city = st.selectbox("🔍 Select Primary City", sorted(CITIES), index=sorted(CITIES).index('Delhi'), key='ca_primary_city')
    with col_compare:
        available = [c for c in sorted(CITIES) if c != city]
        compare_cities = st.multiselect(
            "Compare with (Radar Chart)",
            available,
            default=[c for c in ['Mumbai', 'Kolkata'] if c != city][:2],
            key=f'ca_compare_{city}',
        )

    city_df = df[df['City'] == city]

    # === Danger Alert ===
    danger_alert(df, city=city)

    st.divider()

    # === City Metrics ===
    avg_aqi = city_df['AQI'].mean()
    max_aqi = city_df['AQI'].max()
    min_aqi = city_df['AQI'].min()
    dominant_bucket = city_df['AQI_Bucket'].mode()[0] if len(city_df) > 0 else 'Unknown'

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("📊 Avg AQI", f"{avg_aqi:.0f}")
    with col2:
        st.metric("⬆️ Max AQI", f"{max_aqi:.0f}", delta=f"+{max_aqi-avg_aqi:.0f} vs avg", delta_color="inverse")
    with col3:
        st.metric("⬇️ Min AQI", f"{min_aqi:.0f}")
    with col4:
        st.metric("🏷️ Dominant Category", dominant_bucket)

    st.divider()

    # === Trend Chart ===
    st.markdown(f"### 📈 AQI Trend — {city}")
    trend_fig = trend_chart(df, forecast_df, city)
    st.plotly_chart(trend_fig, use_container_width=True)

    st.divider()

    # === Monthly Heatmap + Pie ===
    col_heat, col_pie = st.columns([1.8, 1])
    with col_heat:
        heat_fig = monthly_heatmap(df, city)
        st.plotly_chart(heat_fig, use_container_width=True)
    with col_pie:
        pie_fig = aqi_distribution_pie(df, city=city)
        st.plotly_chart(pie_fig, use_container_width=True)

    st.divider()

    # === Pollutant Breakdown ===
    st.markdown(f"### 🧪 Pollutant Breakdown — {city}")
    sub = city_df[POLLUTANTS].mean().sort_values(ascending=False)

    fig_bar = go.Figure(go.Bar(
        x=sub.index, y=sub.values,
        marker=dict(
            color=sub.values,
            colorscale='plasma',
            line=dict(color='#111827', width=1)
        ),
        hovertemplate='<b>%{x}</b><br>Avg: %{y:.2f}<extra></extra>',
    ))
    fig_bar.update_layout(
        paper_bgcolor='rgba(17,24,39,0.95)', plot_bgcolor='rgba(17,24,39,0.95)',
        font_color='#e2e8f0',
        title=f"Average Pollutant Concentrations — {city}",
        xaxis_title="Pollutant", yaxis_title="Concentration",
        height=320,
        margin=dict(l=40, r=20, t=50, b=40),
        xaxis=dict(gridcolor='#1e293b'), yaxis=dict(gridcolor='#1e293b'),
    )
    st.plotly_chart(fig_bar, use_container_width=True)

    st.divider()

    # === Radar Chart ===
    if compare_cities:
        st.markdown(f"### 🕸️ Pollutant Profile Radar — {city} vs Others")
        radar_fig = pollutant_radar(df, [city] + compare_cities)
        st.plotly_chart(radar_fig, use_container_width=True)

    st.divider()

    # === Raw Data ===
    with st.expander(f"📋 View Raw Data — {city}"):
        cols_show = ['Date', 'Year', 'Month', 'AQI', 'AQI_Bucket', 'PM2.5', 'PM10', 'NO2', 'SO2', 'O3']
        display_df = city_df[[c for c in cols_show if c in city_df.columns]].sort_values('Date', ascending=False)
        st.dataframe(display_df.head(200), use_container_width=True)