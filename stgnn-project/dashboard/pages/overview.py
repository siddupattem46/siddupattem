"""
Overview Page - STGNN Dashboard
"""
import streamlit as st
import pandas as pd
import numpy as np
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from dashboard.components.charts import city_comparison_bar, aqi_distribution_pie, yearly_trend_multi
from dashboard.components.maps import build_stgnn_graph_map
from dashboard.components.metrics import metric_row, city_ranking_table
from utils.config import CITIES, AQI_COLORS


def show(df, forecast_df):
    st.markdown("""
    <h2 style='color:#00d4ff;margin-bottom:4px;'>🌐 Overview — India Air Quality Intelligence</h2>
    <p style='color:#94a3b8;margin-top:0;'>Spatiotemporal Graph Neural Network Analysis · 26 Cities · 2015–2020</p>
    """, unsafe_allow_html=True)

    st.divider()

    # === Key Metrics ===
    total_records = len(df)
    avg_aqi = df['AQI'].mean()
    most_polluted = df.groupby('City')['AQI'].mean().idxmax()
    cleanest = df.groupby('City')['AQI'].mean().idxmin()
    severe_pct = (df['AQI_Bucket'] == 'Severe').sum() / len(df) * 100

    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("📊 Total Records", f"{total_records:,}")
    with col2:
        st.metric("🌫️ Avg AQI (All)", f"{avg_aqi:.0f}")
    with col3:
        st.metric("🏭 Most Polluted", most_polluted)
    with col4:
        st.metric("🌿 Cleanest City", cleanest)
    with col5:
        st.metric("🚨 Severe Days %", f"{severe_pct:.1f}%")

    st.divider()

    # === STGNN Graph Map ===
    st.markdown("### 🗺️ Spatiotemporal Graph Neural Network — City Connection Map")
    st.markdown(
        "<p style='color:#94a3b8;font-size:13px;'>Edges represent spatial graph connections used by STGNN. "
        "Edge weight = proximity-based adjacency. Node color = average AQI level.</p>",
        unsafe_allow_html=True
    )

    year_sel = st.select_slider(
        "Select Year for Graph Map",
        options=sorted(df['Year'].unique().tolist()),
        value=2019,
        key='overview_year_slider'
    )
    city_sel = st.selectbox("Highlight City (optional)", ["None"] + sorted(CITIES), key='overview_city_sel')
    city_highlight = None if city_sel == "None" else city_sel

    with st.spinner("Rendering STGNN graph..."):
        map_fig = build_stgnn_graph_map(df, selected_year=year_sel, selected_city=city_highlight)
    st.plotly_chart(map_fig, use_container_width=True)

    st.divider()

    # === City Comparison ===
    col_a, col_b = st.columns([1.6, 1])
    with col_a:
        year_bar = st.selectbox("Year for City Comparison", [None] + sorted(df['Year'].unique().tolist()),
                                format_func=lambda x: "All Years" if x is None else str(x), key='bar_year')
        bar_fig = city_comparison_bar(df, year=year_bar)
        st.plotly_chart(bar_fig, use_container_width=True)

    with col_b:
        pie_fig = aqi_distribution_pie(df)
        st.plotly_chart(pie_fig, use_container_width=True)

    st.divider()

    # === Multi-City Yearly Trend ===
    st.markdown("### 📈 Multi-City Yearly AQI Trend")
    default_cities = ['Delhi', 'Mumbai', 'Kolkata', 'Bengaluru', 'Hyderabad', 'Chennai']
    selected_cities = st.multiselect(
        "Choose cities to compare",
        options=sorted(CITIES),
        default=[c for c in default_cities if c in CITIES],
        key='trend_cities'
    )
    if selected_cities:
        trend_fig = yearly_trend_multi(df, selected_cities)
        st.plotly_chart(trend_fig, use_container_width=True)

    st.divider()

    # === Ranking Table ===
    st.markdown("### 🏆 City Pollution Ranking")
    rank_year = st.selectbox("Year", [None] + sorted(df['Year'].unique().tolist()),
                             format_func=lambda x: "All Years" if x is None else str(x), key='rank_year')
    rank_df = city_ranking_table(df, year=rank_year)
    st.dataframe(
        rank_df,
        use_container_width=True,
        column_config={
            "Avg AQI": st.column_config.ProgressColumn("Avg AQI", min_value=0, max_value=500),
        }
    )
