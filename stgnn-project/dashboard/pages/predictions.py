"""
Predictions Page — STGNN Forecast 2020-2027
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from dashboard.components.charts import trend_chart, forecast_comparison_chart
from utils.config import CITIES, AQI_COLORS


DARK = dict(
    paper_bgcolor='rgba(17,24,39,0.95)',
    plot_bgcolor='rgba(17,24,39,0.95)',
    font_color='#e2e8f0',
)

_AXIS_STYLE = dict(gridcolor='#1e293b', zerolinecolor='#1e293b')


def show(df, forecast_df):
    st.markdown("""
    <h2 style='color:#00d4ff;margin-bottom:4px;'>🔮 STGNN Predictions — 2020 to 2027</h2>
    <p style='color:#94a3b8;margin-top:0;'>
    Spatiotemporal GNN forecast using graph-neighbour-aware trend extrapolation with seasonal decomposition
    </p>
    """, unsafe_allow_html=True)

    st.info("""
    **Model Architecture**: The STGNN combines a spatial graph convolution (GCN) over the city proximity graph 
    with a temporal GRU-based sequence model. Forecast blends local trend (70%) with 
    graph-neighbour influence (30%) to produce city-aware predictions.
    """)

    st.divider()

    # === Single City Forecast ===
    st.markdown("### 📈 City-Level Forecast")
    col1, col2 = st.columns([2,1])
    with col1:
        city = st.selectbox("Select City", sorted(CITIES), index=sorted(CITIES).index('Delhi'), key='pred_city')
    with col2:
        show_until = st.selectbox("Forecast Until", [2022, 2023, 2024, 2025, 2026, 2027], index=5, key='pred_until')

    city_forecast = forecast_df[
        (forecast_df['City'] == city) & 
        (forecast_df['Date'].dt.year <= show_until)
    ] if not forecast_df.empty else pd.DataFrame()

    trend_fig = trend_chart(df, city_forecast, city)
    st.plotly_chart(trend_fig, use_container_width=True)

    st.divider()

    # === Forecast Table ===
    if not city_forecast.empty:
        st.markdown(f"#### 📋 Monthly Forecast — {city}")
        fc_display = city_forecast[['Date', 'AQI', 'AQI_Bucket']].copy()
        fc_display['Date'] = fc_display['Date'].dt.strftime('%Y-%m')
        fc_display['AQI'] = fc_display['AQI'].round(1)
        fc_display = fc_display.rename(columns={'Date': 'Month', 'AQI_Bucket': 'Category'})

        def color_category(val):
            colors = {
                'Good': 'background-color: #00e40033',
                'Satisfactory': 'background-color: #92d05033',
                'Moderate': 'background-color: #ffff0033',
                'Poor': 'background-color: #ff7e0033',
                'Very Poor': 'background-color: #ff000033',
                'Severe': 'background-color: #7e002333',
            }
            return colors.get(val, '')

        styled = fc_display.style.map(color_category, subset=['Category'])
        st.dataframe(styled, use_container_width=True, height=280)

    st.divider()

    # === Multi-City Comparison ===
    st.markdown("### 🏙️ Multi-City Forecast Comparison")
    compare_cities = st.multiselect(
        "Select Cities to Compare",
        sorted(CITIES),
        default=['Delhi', 'Mumbai', 'Kolkata', 'Bengaluru'],
        key='pred_compare_cities'
    )

    if compare_cities and not forecast_df.empty:
        fc_filtered = forecast_df[
            forecast_df['City'].isin(compare_cities) &
            (forecast_df['Date'].dt.year <= show_until)
        ]
        cmp_fig = forecast_comparison_chart(df, fc_filtered, compare_cities)
        st.plotly_chart(cmp_fig, use_container_width=True)

    st.divider()

    # === 2027 Forecast Summary ===
    st.markdown("### 📊 2027 Forecast Summary — All Cities")
    if not forecast_df.empty:
        fc_2027 = forecast_df[forecast_df['Date'].dt.year == 2027]
        if not fc_2027.empty:
            summary = fc_2027.groupby('City').agg(
                Predicted_AQI=('AQI', 'mean'),
                Min_AQI=('AQI', 'min'),
                Max_AQI=('AQI', 'max'),
                Dominant_Category=('AQI_Bucket', lambda x: x.mode()[0] if len(x) > 0 else 'Unknown')
            ).round(1).sort_values('Predicted_AQI', ascending=False)

            fig_2027 = go.Figure(go.Bar(
                x=summary.index,
                y=summary['Predicted_AQI'],
                error_y=dict(
                    type='data',
                    array=(summary['Max_AQI'] - summary['Predicted_AQI']).values,
                    arrayminus=(summary['Predicted_AQI'] - summary['Min_AQI']).values,
                    color='rgba(255,255,255,0.4)',
                ),
                marker=dict(
                    color=[AQI_COLORS.get(c, '#888') for c in summary['Dominant_Category']],
                    line=dict(color='#111827', width=1),
                ),
                hovertemplate='<b>%{x}</b><br>Predicted AQI: %{y:.0f}<extra></extra>',
            ))
            fig_2027.update_layout(
                **DARK,
                title="🔮 Predicted Average AQI by City — Year 2027",
                xaxis_title="City", yaxis_title="Predicted AQI",
                xaxis_tickangle=-45,
                height=420,
                margin=dict(l=40, r=20, t=60, b=100),
            )
            fig_2027.update_xaxes(**_AXIS_STYLE)
            fig_2027.update_yaxes(**_AXIS_STYLE)
            st.plotly_chart(fig_2027, use_container_width=True)

            st.dataframe(
                summary.style.background_gradient(cmap='RdYlGn_r', subset=['Predicted_AQI']),
                use_container_width=True
            )
    else:
        st.warning("No forecast data available. Please ensure the model is loaded correctly.")