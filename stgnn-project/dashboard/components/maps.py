"""
Map components - Spatial Graph Visualization
"""
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from utils.config import CITIES, CITY_COORDS, AQI_COLORS
from preprocessing.graph_builder import build_adjacency_matrix


def aqi_to_color(aqi):
    if aqi <= 50:   return '#00e400'
    if aqi <= 100:  return '#92d050'
    if aqi <= 200:  return '#ffff00'
    if aqi <= 300:  return '#ff7e00'
    if aqi <= 400:  return '#ff0000'
    return '#7e0023'


def build_stgnn_graph_map(df, selected_year=None, selected_city=None):
    """
    Interactive Spatiotemporal Graph Neural Network visualization map.
    Shows cities as nodes and edges as connections weighted by spatial proximity + AQI correlation.
    """
    sub = df.copy()
    if selected_year:
        sub = sub[sub['Year'] == selected_year]

    city_aqi = sub.groupby('City')['AQI'].mean().to_dict()
    adj, dist_matrix, cities = build_adjacency_matrix()
    city_idx = {c: i for i, c in enumerate(cities)}

    fig = go.Figure()

    # === Draw Edges (Graph Connections) ===
    n = len(cities)
    for i in range(n):
        for j in range(i+1, n):
            w = adj[i, j]
            if w < 0.05:
                continue
            c1, c2 = cities[i], cities[j]
            lat1, lon1 = CITY_COORDS[c1]
            lat2, lon2 = CITY_COORDS[c2]

            aqi1 = city_aqi.get(c1, 150)
            aqi2 = city_aqi.get(c2, 150)
            avg_aqi = (aqi1 + aqi2) / 2

            is_highlighted = selected_city and (c1 == selected_city or c2 == selected_city)
            opacity = min(w * 1.5, 0.9) if is_highlighted else min(w * 0.6, 0.4)
            line_width = 3 if is_highlighted else max(1, w * 2.5)

            fig.add_trace(go.Scattergeo(
                lon=[lon1, lon2, None],
                lat=[lat1, lat2, None],
                mode='lines',
                line=dict(width=line_width, color=aqi_to_color(avg_aqi)),
                opacity=opacity,
                showlegend=False,
                hoverinfo='skip',
            ))

    # === Draw Nodes (Cities) ===
    lats, lons, names, aqi_vals, colors, sizes, hover = [], [], [], [], [], [], []
    for city in cities:
        lat, lon = CITY_COORDS[city]
        aqi = city_aqi.get(city, np.nan)
        color = aqi_to_color(aqi) if not np.isnan(aqi) else '#888'
        size = 20 + (aqi / 30) if not np.isnan(aqi) else 18
        size = min(size, 55)

        bucket = 'Unknown'
        if not np.isnan(aqi):
            if aqi <= 50:   bucket = 'Good'
            elif aqi <= 100: bucket = 'Satisfactory'
            elif aqi <= 200: bucket = 'Moderate'
            elif aqi <= 300: bucket = 'Poor'
            elif aqi <= 400: bucket = 'Very Poor'
            else:            bucket = 'Severe'

        selected_marker = '⭐ ' if city == selected_city else ''
        lats.append(lat); lons.append(lon)
        names.append(city); aqi_vals.append(round(aqi, 1) if not np.isnan(aqi) else 0)
        colors.append(color); sizes.append(size)
        aqi_str = f"{aqi:.0f}" if not np.isnan(aqi) else "N/A"
        hover.append(f"<b>{selected_marker}{city}</b><br>Avg AQI: {aqi_str}<br>Category: {bucket}")

    fig.add_trace(go.Scattergeo(
        lat=lats, lon=lons,
        mode='markers+text',
        text=names,
        textposition='top center',
        textfont=dict(size=9, color='white'),
        marker=dict(
            size=sizes,
            color=colors,
            line=dict(color='white', width=1.5),
            symbol='circle',
        ),
        hovertext=hover,
        hoverinfo='text',
        name='Cities',
        showlegend=False,
    ))

    # === Legend ===
    legend_items = [
        ('Good ≤50',       '#00e400'),
        ('Satisfactory ≤100', '#92d050'),
        ('Moderate ≤200',  '#ffff00'),
        ('Poor ≤300',      '#ff7e00'),
        ('Very Poor ≤400', '#ff0000'),
        ('Severe >400',    '#7e0023'),
    ]
    for label, color in legend_items:
        fig.add_trace(go.Scattergeo(
            lat=[None], lon=[None],
            mode='markers',
            marker=dict(size=12, color=color),
            name=label, showlegend=True,
        ))

    year_label = str(selected_year) if selected_year else "2015–2020"
    fig.update_layout(
        title=dict(
            text=f"🗺️ STGNN Spatial Graph — India Air Quality {year_label}",
            font=dict(size=16, color='#00d4ff'),
            x=0.5,
        ),
        paper_bgcolor='#0a0e1a',
        plot_bgcolor='#0a0e1a',
        font_color='#e2e8f0',
        geo=dict(
            scope='asia',
            center=dict(lat=22, lon=80),
            projection_scale=4.5,
            bgcolor='#0a0e1a',
            landcolor='#1a2235',
            oceancolor='#0d1117',
            lakecolor='#0d1117',
            rivercolor='#0d1117',
            coastlinecolor='#2d3748',
            countrycolor='#2d3748',
            showland=True, showocean=True,
            showlakes=True, showrivers=True,
            showcountries=True,
            resolution=50,
        ),
        legend=dict(
            bgcolor='rgba(10,14,26,0.85)',
            bordercolor='#1e293b',
            borderwidth=1,
            font=dict(size=11),
            x=0.01, y=0.01,
            xanchor='left', yanchor='bottom',
        ),
        height=620,
        margin=dict(l=0, r=0, t=60, b=0),
    )
    return fig


def build_risk_map(df, forecast_df=None, mode='historical'):
    """Build AQI risk choropleth-style bubble map."""
    if mode == 'forecast' and forecast_df is not None and not forecast_df.empty:
        # Use latest forecast year
        fc = forecast_df[forecast_df['Date'].dt.year == 2027]
        city_aqi = fc.groupby('City')['AQI'].mean().to_dict()
        title_suffix = "Forecast 2027"
    else:
        city_aqi = df.groupby('City')['AQI'].mean().to_dict()
        title_suffix = "Historical Average 2015–2020"

    lats, lons, names, aqis, colors, sizes, hover = [], [], [], [], [], [], []
    for city in CITIES:
        if city not in CITY_COORDS:
            continue
        lat, lon = CITY_COORDS[city]
        aqi = city_aqi.get(city, np.nan)
        color = aqi_to_color(aqi) if not np.isnan(aqi) else '#555'
        size = 15 + (aqi / 20) if not np.isnan(aqi) else 15
        size = min(size, 70)

        def bucket(v):
            if np.isnan(v): return 'Unknown'
            if v<=50: return '🟢 Good'
            if v<=100: return '🟡 Satisfactory'
            if v<=200: return '🟠 Moderate'
            if v<=300: return '🔴 Poor'
            if v<=400: return '🔴 Very Poor'
            return '🟣 Severe'

        lats.append(lat); lons.append(lon)
        names.append(city); aqis.append(round(aqi,1) if not np.isnan(aqi) else 0)
        colors.append(color); sizes.append(size)
        b = bucket(aqi)
        aqi_str = f"{aqi:.0f}" if not np.isnan(aqi) else "N/A"
        hover.append(f"<b>{city}</b><br>AQI: {aqi_str}<br>Status: {b}")

    fig = go.Figure(go.Scattergeo(
        lat=lats, lon=lons,
        mode='markers+text',
        text=names,
        textposition='top center',
        textfont=dict(size=9, color='white'),
        marker=dict(size=sizes, color=colors, line=dict(color='white', width=1.5), opacity=0.85),
        hovertext=hover, hoverinfo='text',
        name='AQI Risk',
    ))

    fig.update_layout(
        title=dict(text=f"⚠️ Pollution Risk Map — {title_suffix}", font=dict(size=15, color='#00d4ff'), x=0.5),
        paper_bgcolor='#0a0e1a', font_color='#e2e8f0',
        geo=dict(
            scope='asia', center=dict(lat=22, lon=80), projection_scale=4.5,
            bgcolor='#0a0e1a', landcolor='#1a2235', oceancolor='#0d1117',
            coastlinecolor='#2d3748', countrycolor='#2d3748',
            showland=True, showocean=True, showcountries=True, resolution=50,
        ),
        height=560, margin=dict(l=0, r=0, t=60, b=0),
    )
    return fig