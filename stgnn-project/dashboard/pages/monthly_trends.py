"""
Monthly Trends Page
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from dashboard.components.charts import monthly_heatmap
from utils.config import CITIES, AQI_COLORS, MONTHS


DARK = dict(
    paper_bgcolor='rgba(17,24,39,0.95)',
    plot_bgcolor='rgba(17,24,39,0.95)',
    font_color='#e2e8f0',
    xaxis=dict(gridcolor='#1e293b', zerolinecolor='#1e293b'),
    yaxis=dict(gridcolor='#1e293b', zerolinecolor='#1e293b'),
)


def show(df, forecast_df):
    st.markdown("""
    <h2 style='color:#00d4ff;margin-bottom:4px;'>📅 Monthly Trend Analysis</h2>
    <p style='color:#94a3b8;margin-top:0;'>Seasonal patterns, monthly breakdowns, and temporal heatmaps</p>
    """, unsafe_allow_html=True)

    st.divider()

    col1, col2 = st.columns(2)
    with col1:
        selected_cities = st.multiselect(
            "🏙️ Select Cities",
            sorted(CITIES),
            default=['Delhi', 'Mumbai', 'Bengaluru', 'Chennai'],
            key='monthly_cities'
        )
    with col2:
        selected_year = st.selectbox(
            "📅 Select Year",
            [None] + sorted(df['Year'].unique().tolist()),
            format_func=lambda x: "All Years" if x is None else str(x),
            key='monthly_year'
        )

    if not selected_cities:
        st.warning("Please select at least one city.")
        return

    sub = df[df['City'].isin(selected_cities)].copy()
    if selected_year:
        sub = sub[sub['Year'] == selected_year]

    # === Monthly Box Plot ===
    st.markdown("### 📦 Monthly AQI Distribution (Box Plot)")
    month_df = sub.copy()
    month_df['MonthName'] = month_df['Month'].apply(lambda m: MONTHS[int(m)-1])
    month_df['MonthNum'] = month_df['Month'].astype(int)
    month_df = month_df.sort_values('MonthNum')

    palette = px.colors.qualitative.Plotly
    fig_box = go.Figure()
    for i, city in enumerate(selected_cities):
        city_sub = month_df[month_df['City'] == city]
        fig_box.add_trace(go.Box(
            x=city_sub['MonthName'],
            y=city_sub['AQI'],
            name=city,
            marker=dict(color=palette[i % len(palette)]),
            boxmean=True,
        ))
    fig_box.update_layout(
        **DARK,
        title="Monthly AQI Distribution by City",
        xaxis_title="Month", yaxis_title="AQI",
        boxmode='group',
        height=400,
        margin=dict(l=40, r=20, t=60, b=40),
        legend=dict(bgcolor='rgba(0,0,0,0.3)'),
    )
    st.plotly_chart(fig_box, use_container_width=True)

    st.divider()

    # === Monthly Line Trends ===
    st.markdown("### 📈 Monthly Average AQI — Line Chart")
    fig_line = go.Figure()
    for i, city in enumerate(selected_cities):
        city_sub = sub[sub['City'] == city].groupby('Month')['AQI'].mean().reset_index()
        city_sub['MonthName'] = city_sub['Month'].apply(lambda m: MONTHS[int(m)-1])
        fig_line.add_trace(go.Scatter(
            x=city_sub['MonthName'], y=city_sub['AQI'],
            mode='lines+markers', name=city,
            line=dict(color=palette[i % len(palette)], width=2.5),
            marker=dict(size=8),
        ))
    fig_line.update_layout(
        **DARK,
        title="Monthly Average AQI",
        xaxis_title="Month", yaxis_title="Avg AQI",
        height=380,
        margin=dict(l=40, r=20, t=60, b=40),
        legend=dict(bgcolor='rgba(0,0,0,0.3)'),
    )
    st.plotly_chart(fig_line, use_container_width=True)

    st.divider()

    # === Heatmaps per city ===
    st.markdown("### 🗓️ Monthly AQI Heatmaps (Year × Month)")
    for city in selected_cities:
        heat_fig = monthly_heatmap(df, city)
        st.plotly_chart(heat_fig, use_container_width=True)

    st.divider()

    # === Seasonal Summary Table ===
    st.markdown("### 📊 Seasonal Summary")
    season_map = {
        1: 'Winter', 2: 'Winter', 3: 'Spring', 4: 'Spring',
        5: 'Summer', 6: 'Summer', 7: 'Monsoon', 8: 'Monsoon',
        9: 'Monsoon', 10: 'Autumn', 11: 'Autumn', 12: 'Winter'
    }
    sub['Season'] = sub['Month'].map(season_map)
    seasonal = sub.groupby(['City', 'Season'])['AQI'].mean().unstack().round(1)
    st.dataframe(seasonal.style.background_gradient(cmap='RdYlGn_r', axis=None), use_container_width=True)
