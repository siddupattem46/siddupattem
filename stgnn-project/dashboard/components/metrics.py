"""
Metrics display components
"""
import streamlit as st
import pandas as pd
import numpy as np
from utils.config import AQI_COLORS


def aqi_badge(value, bucket):
    color = AQI_COLORS.get(bucket, '#888888')
    st.markdown(
        f"""<div style="display:inline-block;padding:6px 16px;border-radius:20px;
        background:{color}22;border:1.5px solid {color};color:{color};
        font-weight:bold;font-size:14px;">{int(value) if not pd.isna(value) else 'N/A'} · {bucket}</div>""",
        unsafe_allow_html=True
    )


def metric_row(metrics_dict):
    """Display a row of metric cards."""
    cols = st.columns(len(metrics_dict))
    for col, (label, (value, delta, icon)) in zip(cols, metrics_dict.items()):
        with col:
            st.metric(label=f"{icon} {label}", value=value, delta=delta)


def danger_alert(df, city=None):
    """Show danger alert if AQI is in severe/very poor range."""
    sub = df if city is None else df[df['City'] == city]
    latest = sub.sort_values('Date').tail(30)
    avg = latest['AQI'].mean()

    if avg > 400:
        st.error(f"🚨 **SEVERE POLLUTION ALERT** — Avg AQI: {avg:.0f}. Dangerous for all groups!")
    elif avg > 300:
        st.warning(f"⚠️ **Very Poor Air Quality** — Avg AQI: {avg:.0f}. Avoid outdoor activities.")
    elif avg > 200:
        st.warning(f"🟠 **Poor Air Quality** — Avg AQI: {avg:.0f}. Sensitive groups take precautions.")
    elif avg > 100:
        st.info(f"🟡 **Moderate Air Quality** — Avg AQI: {avg:.0f}. Sensitive individuals may be affected.")
    else:
        st.success(f"✅ **Good Air Quality** — Avg AQI: {avg:.0f}. Safe for all groups.")


def pollution_gauge(aqi_value):
    """Return a mini gauge-style display string."""
    levels = [
        (50,  '🟢', 'Good'),
        (100, '🟡', 'Satisfactory'),
        (200, '🟠', 'Moderate'),
        (300, '🔴', 'Poor'),
        (400, '🔴', 'Very Poor'),
    ]
    for threshold, emoji, label in levels:
        if aqi_value <= threshold:
            return emoji, label
    return '🟣', 'Severe'


def city_ranking_table(df, year=None):
    """Return a styled ranking DataFrame."""
    sub = df if year is None else df[df['Year'] == year]
    rank = sub.groupby('City')['AQI'].mean().sort_values(ascending=False).reset_index()
    rank.columns = ['City', 'Avg AQI']
    rank['Avg AQI'] = rank['Avg AQI'].round(1)

    def label_bucket(v):
        if v <= 50:   return '🟢 Good'
        if v <= 100:  return '🟡 Satisfactory'
        if v <= 200:  return '🟠 Moderate'
        if v <= 300:  return '🔴 Poor'
        if v <= 400:  return '🔴 Very Poor'
        return '🟣 Severe'

    rank['Category'] = rank['Avg AQI'].apply(label_bucket)
    rank.index = rank.index + 1
    return rank
