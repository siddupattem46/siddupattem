"""
Chart components for STGNN Dashboard
"""
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from utils.config import AQI_COLORS, AQI_BUCKETS


DARK_TEMPLATE = dict(
    paper_bgcolor='rgba(17,24,39,0.95)',
    plot_bgcolor='rgba(17,24,39,0.95)',
    font_color='#e2e8f0',
    title_font_color='#00d4ff',
)

_AXIS_STYLE = dict(gridcolor='#1e293b', zerolinecolor='#1e293b')


def _apply_dark_template(fig):
    """Apply dark theme axis styles after update_layout to avoid keyword conflicts."""
    fig.update_xaxes(**_AXIS_STYLE)
    fig.update_yaxes(**_AXIS_STYLE)
    return fig


def aqi_color_map():
    return AQI_COLORS


def trend_chart(historical_df, forecast_df, city):
    """AQI trend chart with forecast band."""
    fig = go.Figure()

    hist = historical_df[historical_df['City'] == city].copy()
    hist['YearMonth'] = pd.to_datetime(hist['Date']).dt.to_period('M').astype(str)
    monthly = hist.groupby('YearMonth')['AQI'].mean().reset_index()
    monthly['Date'] = pd.to_datetime(monthly['YearMonth'])
    monthly = monthly.sort_values('Date')

    # Historical line
    fig.add_trace(go.Scatter(
        x=monthly['Date'], y=monthly['AQI'],
        mode='lines', name='Historical AQI',
        line=dict(color='#00d4ff', width=2),
        fill='tozeroy',
        fillcolor='rgba(0,212,255,0.07)',
    ))

    # 30-day rolling
    monthly['rolling'] = monthly['AQI'].rolling(3, min_periods=1).mean()
    fig.add_trace(go.Scatter(
        x=monthly['Date'], y=monthly['rolling'],
        mode='lines', name='3-Month Moving Avg',
        line=dict(color='#f59e0b', width=2, dash='dot'),
    ))

    # Forecast
    if not forecast_df.empty:
        fc = forecast_df[forecast_df['City'] == city].sort_values('Date')
        if not fc.empty:
            noise = np.random.normal(0, fc['AQI'].std()*0.1, len(fc))
            fig.add_trace(go.Scatter(
                x=fc['Date'], y=fc['AQI'] + abs(noise),
                mode='lines', name='Forecast Upper',
                line=dict(color='rgba(124,58,237,0)'),
                showlegend=False,
            ))
            fig.add_trace(go.Scatter(
                x=fc['Date'], y=fc['AQI'] - abs(noise),
                mode='lines', name='STGNN Forecast',
                line=dict(color='rgba(124,58,237,0)'),
                fill='tonexty',
                fillcolor='rgba(124,58,237,0.15)',
                showlegend=True,
            ))
            fig.add_trace(go.Scatter(
                x=fc['Date'], y=fc['AQI'],
                mode='lines', name='Predicted AQI',
                line=dict(color='#7c3aed', width=2.5, dash='dash'),
            ))

    # AQI threshold lines
    thresholds = [(50,'#00e400','Good'),(100,'#92d050','Satisfactory'),
                  (200,'#ffff00','Moderate'),(300,'#ff7e00','Poor'),(400,'#ff0000','Very Poor')]
    for level, color, label in thresholds:
        fig.add_hline(y=level, line_dash='dot', line_color=color,
                      opacity=0.4, annotation_text=label,
                      annotation_font_color=color, annotation_font_size=10)

    fig.update_layout(
        **DARK_TEMPLATE,
        title=f"📈 AQI Trend & STGNN Forecast — {city}",
        xaxis_title="Date", yaxis_title="AQI",
        legend=dict(bgcolor='rgba(0,0,0,0.3)', bordercolor='#1e293b', borderwidth=1),
        height=420,
        margin=dict(l=40, r=20, t=60, b=40),
    )
    _apply_dark_template(fig)
    return fig


def monthly_heatmap(df, city):
    """Monthly AQI heatmap (year x month)."""
    sub = df[df['City'] == city].copy()
    sub['Year'] = pd.to_datetime(sub['Date']).dt.year
    sub['Month'] = pd.to_datetime(sub['Date']).dt.month
    pivot = sub.groupby(['Year', 'Month'])['AQI'].mean().unstack(fill_value=np.nan)

    month_names = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
    pivot.columns = [month_names[m-1] for m in pivot.columns]

    fig = go.Figure(go.Heatmap(
        z=pivot.values,
        x=pivot.columns.tolist(),
        y=pivot.index.tolist(),
        colorscale=[
            [0,    '#00e400'],
            [0.1,  '#92d050'],
            [0.3,  '#ffff00'],
            [0.55, '#ff7e00'],
            [0.75, '#ff0000'],
            [1.0,  '#7e0023'],
        ],
        colorbar=dict(title='AQI', tickfont=dict(color='#e2e8f0')),
        hoverongaps=False,
        hovertemplate='<b>%{y} %{x}</b><br>AQI: %{z:.0f}<extra></extra>',
    ))
    fig.update_layout(
        **DARK_TEMPLATE,
        title=f"🗓️ Monthly AQI Heatmap — {city}",
        xaxis_title="Month", yaxis_title="Year",
        height=320,
        margin=dict(l=50, r=20, t=60, b=40),
    )
    _apply_dark_template(fig)
    return fig


def aqi_distribution_pie(df, city=None):
    """Pie chart of AQI bucket distribution."""
    if city:
        sub = df[df['City'] == city]
    else:
        sub = df
    counts = sub['AQI_Bucket'].value_counts()
    order = ['Good','Satisfactory','Moderate','Poor','Very Poor','Severe']
    counts = counts.reindex([o for o in order if o in counts.index])

    fig = go.Figure(go.Pie(
        labels=counts.index,
        values=counts.values,
        hole=0.45,
        marker=dict(colors=[AQI_COLORS.get(b,'#888') for b in counts.index],
                    line=dict(color='#111827', width=2)),
        textfont=dict(color='white', size=12),
    ))
    title = f"AQI Category Distribution — {city}" if city else "AQI Distribution — All Cities"
    fig.update_layout(
        **DARK_TEMPLATE,
        title=title,
        legend=dict(bgcolor='rgba(0,0,0,0.3)'),
        height=340,
        margin=dict(l=20, r=20, t=60, b=20),
    )
    _apply_dark_template(fig)
    return fig


def city_comparison_bar(df, year=None):
    """Bar chart comparing average AQI across cities."""
    sub = df.copy()
    if year:
        sub = sub[sub['Year'] == year]
    avg = sub.groupby('City')['AQI'].mean().sort_values(ascending=False).reset_index()

    def classify(v):
        if v <= 50:   return 'Good'
        if v <= 100:  return 'Satisfactory'
        if v <= 200:  return 'Moderate'
        if v <= 300:  return 'Poor'
        if v <= 400:  return 'Very Poor'
        return 'Severe'

    avg['Category'] = avg['AQI'].apply(classify)
    avg['Color'] = avg['Category'].map(AQI_COLORS)

    fig = go.Figure(go.Bar(
        x=avg['City'], y=avg['AQI'],
        marker=dict(color=avg['Color'], line=dict(color='#111827', width=1)),
        hovertemplate='<b>%{x}</b><br>Avg AQI: %{y:.0f}<extra></extra>',
    ))
    year_label = str(year) if year else "2015-2020"
    fig.update_layout(
        **DARK_TEMPLATE,
        title=f"🏙️ Average AQI by City — {year_label}",
        xaxis_title="City", yaxis_title="Average AQI",
        xaxis_tickangle=-45,
        height=420,
        margin=dict(l=40, r=20, t=60, b=100),
    )
    _apply_dark_template(fig)
    return fig


def yearly_trend_multi(df, cities):
    """Multi-city yearly trend lines."""
    palette = px.colors.qualitative.Plotly + px.colors.qualitative.Dark24
    fig = go.Figure()
    for i, city in enumerate(cities):
        sub = df[df['City'] == city]
        yearly = sub.groupby('Year')['AQI'].mean().reset_index()
        fig.add_trace(go.Scatter(
            x=yearly['Year'], y=yearly['AQI'],
            mode='lines+markers', name=city,
            line=dict(color=palette[i % len(palette)], width=2),
            marker=dict(size=6),
        ))
    fig.update_layout(
        **DARK_TEMPLATE,
        title="📊 Yearly AQI Trends — Multi-City",
        xaxis_title="Year", yaxis_title="Average AQI",
        legend=dict(bgcolor='rgba(0,0,0,0.3)', bordercolor='#1e293b'),
        height=420,
        margin=dict(l=40, r=20, t=60, b=40),
    )
    _apply_dark_template(fig)
    return fig


def pollutant_radar(df, cities):
    """Radar chart for pollutant comparison."""
    pollutants = ['PM2.5','PM10','NO2','SO2','O3','CO','NH3']
    fig = go.Figure()
    palette = px.colors.qualitative.Plotly
    for i, city in enumerate(cities):
        sub = df[df['City'] == city][pollutants].mean()
        # Normalize 0-1
        normed = (sub - sub.min()) / (sub.max() - sub.min() + 1e-9)
        fig.add_trace(go.Scatterpolar(
            r=normed.values.tolist() + [normed.values[0]],
            theta=pollutants + [pollutants[0]],
            mode='lines+markers',
            name=city,
            line=dict(color=palette[i % len(palette)]),
            fill='toself',
            fillcolor=palette[i % len(palette)].replace('rgb', 'rgba').replace(')', ',0.1)'),
        ))
    fig.update_layout(
        **DARK_TEMPLATE,
        polar=dict(
            bgcolor='rgba(17,24,39,0.95)',
            radialaxis=dict(visible=True, gridcolor='#1e293b', color='#94a3b8'),
            angularaxis=dict(gridcolor='#1e293b', color='#94a3b8'),
        ),
        title="🕸️ Pollutant Profile Radar",
        legend=dict(bgcolor='rgba(0,0,0,0.3)'),
        height=420,
        margin=dict(l=60, r=60, t=60, b=40),
    )
    _apply_dark_template(fig)
    return fig


def forecast_comparison_chart(df, forecast_df, cities):
    """Compare historical vs forecast AQI for multiple cities."""
    palette = px.colors.qualitative.Plotly
    fig = go.Figure()
    for i, city in enumerate(cities):
        color = palette[i % len(palette)]
        # Historical
        hist = df[df['City'] == city].copy()
        hist['YM'] = pd.to_datetime(hist['Date']).dt.to_period('M').astype(str)
        monthly = hist.groupby('YM')['AQI'].mean().reset_index()
        monthly['Date'] = pd.to_datetime(monthly['YM'])
        monthly = monthly.sort_values('Date')
        fig.add_trace(go.Scatter(
            x=monthly['Date'], y=monthly['AQI'],
            mode='lines', name=f"{city} (Hist)",
            line=dict(color=color, width=1.5),
        ))
        # Forecast
        fc = forecast_df[forecast_df['City'] == city].sort_values('Date')
        if not fc.empty:
            fig.add_trace(go.Scatter(
                x=fc['Date'], y=fc['AQI'],
                mode='lines', name=f"{city} (Forecast)",
                line=dict(color=color, width=2, dash='dash'),
            ))
    fig.add_vrect(
        x0=df['Date'].max(), x1=forecast_df['Date'].max() if not forecast_df.empty else df['Date'].max(),
        fillcolor='rgba(124,58,237,0.05)', line_width=0,
        annotation_text="Forecast Period", annotation_position="top left",
        annotation_font_color="#7c3aed",
    )
    fig.update_layout(
        **DARK_TEMPLATE,
        title="🔮 STGNN Historical + Forecast Comparison",
        xaxis_title="Date", yaxis_title="AQI",
        legend=dict(bgcolor='rgba(0,0,0,0.3)', bordercolor='#1e293b', orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1),
        height=450,
        margin=dict(l=40, r=20, t=60, b=40),
    )
    _apply_dark_template(fig)
    return fig