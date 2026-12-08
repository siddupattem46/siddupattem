"""
Helper utilities for STGNN project
"""
import pandas as pd
import numpy as np
from utils.config import AQI_BUCKETS, AQI_COLORS


def classify_aqi(aqi_value):
    """Classify AQI value into bucket."""
    if pd.isna(aqi_value):
        return 'Unknown'
    aqi_value = float(aqi_value)
    for bucket, info in AQI_BUCKETS.items():
        lo, hi = info['range']
        if lo <= aqi_value <= hi:
            return bucket
    return 'Severe' if aqi_value > 400 else 'Unknown'


def get_aqi_color(bucket_or_value):
    """Return hex color for AQI bucket or numeric value."""
    if isinstance(bucket_or_value, str):
        return AQI_COLORS.get(bucket_or_value, '#888888')
    bucket = classify_aqi(bucket_or_value)
    return AQI_COLORS.get(bucket, '#888888')


def format_aqi_label(aqi_value):
    """Format AQI with classification."""
    bucket = classify_aqi(aqi_value)
    return f"{int(aqi_value)} ({bucket})"


def get_month_name(month_num):
    months = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
    return months[int(month_num) - 1]


def compute_rolling_average(series, window=30):
    return series.rolling(window=window, min_periods=1).mean()
