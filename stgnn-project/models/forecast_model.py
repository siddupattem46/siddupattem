"""
Forecast Model - STGNN-inspired AQI Forecasting
Uses a simplified spatiotemporal approach with graph-aware smoothing.
"""
import numpy as np
import pandas as pd
from scipy.stats import linregress
import os, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.config import CITIES, CITY_COORDS, POLLUTANTS
from preprocessing.graph_builder import build_adjacency_matrix


def get_monthly_avg(df, city=None):
    """Get monthly average AQI per city."""
    if city:
        sub = df[df['City'] == city].copy()
    else:
        sub = df.copy()
    sub['YearMonth'] = sub['Date'].dt.to_period('M')
    monthly = sub.groupby(['City', 'YearMonth'])['AQI'].mean().reset_index()
    monthly['YearMonth'] = monthly['YearMonth'].astype(str)
    monthly['Date'] = pd.to_datetime(monthly['YearMonth'])
    return monthly


def get_yearly_avg(df):
    return df.groupby(['City', 'Year'])['AQI'].mean().reset_index()


def stgnn_forecast(df, target_city, months_ahead=84):
    """
    Spatiotemporal forecast using:
    1. Local trend from historical monthly AQI
    2. Graph-neighbor influence (weighted by adjacency)
    3. Seasonal decomposition
    Returns monthly forecast as DataFrame.
    """
    adj, _, cities = build_adjacency_matrix()
    city_idx = {c: i for i, c in enumerate(cities)}

    monthly = get_monthly_avg(df)

    def city_forecast_series(city, n_months):
        city_data = monthly[monthly['City'] == city].sort_values('Date')
        if len(city_data) < 6:
            return None, None
        aqi = city_data['AQI'].values
        t = np.arange(len(aqi))
        slope, intercept, _, _, _ = linregress(t, aqi)

        # Seasonal component: deviation of each month from the global mean
        city_data = city_data.copy()
        city_data['month'] = city_data['Date'].dt.month
        seasonal = city_data.groupby('month')['AQI'].mean().to_dict()
        global_mean = city_data['AQI'].mean()

        last_date = city_data['Date'].max()
        future_dates = pd.date_range(
            start=last_date + pd.offsets.MonthBegin(1), periods=n_months, freq='MS'
        )
        seasonal_component = np.array(
            [seasonal.get(d.month, global_mean) - global_mean for d in future_dates]
        )

        # Fix 1: anchor the trend to the 12-month trailing mean rather than
        # extrapolating the raw regression line far into the future.
        # A naive linear fit over 2015-2020 includes COVID lockdown months
        # (early 2020) which pull the slope sharply downward — extrapolating
        # that 7 years out produces absurdly optimistic "Good" AQI for Delhi.
        anchor = np.mean(aqi[-12:]) if len(aqi) >= 12 else aqi.mean()

        # Fix 2: dampen the slope to 20% of the fitted value.
        # Real-world AQI trends don't continue linearly for 7 years;
        # structural factors (traffic, industry, policy) create mean-reversion.
        dampened_slope = slope * 0.2
        future_t = np.arange(1, n_months + 1)
        trend = anchor + dampened_slope * future_t

        forecast = trend + seasonal_component

        # Fix 3: floor at 40% of global mean (not hardcoded 10).
        # Prevents polluted cities forecasting "Good" AQI they have never
        # historically achieved, while still allowing genuinely clean cities
        # like Aizawl to forecast low values.
        observed_floor = max(global_mean * 0.4, 10)
        forecast = np.clip(forecast, observed_floor, 500)
        return future_dates, forecast

    if target_city not in city_idx:
        return pd.DataFrame()

    # Get target city raw forecast
    t_dates, t_forecast = city_forecast_series(target_city, months_ahead)
    if t_dates is None:
        return pd.DataFrame()

    # Graph-neighbor smoothing
    idx = city_idx[target_city]
    neighbor_weights = adj[idx]
    total_weight = neighbor_weights.sum() + 1e-9
    neighbor_contribution = np.zeros(months_ahead)

    for neighbor, nidx in city_idx.items():
        if neighbor == target_city or neighbor_weights[nidx] < 0.01:
            continue
        n_dates, n_forecast = city_forecast_series(neighbor, months_ahead)
        if n_dates is None:
            continue
        neighbor_contribution += neighbor_weights[nidx] * n_forecast / total_weight

    # Blend: 70% local + 30% graph neighbors
    blended = 0.7 * t_forecast + 0.3 * neighbor_contribution

    def classify_aqi(v):
        if v <= 50:   return 'Good'
        if v <= 100:  return 'Satisfactory'
        if v <= 200:  return 'Moderate'
        if v <= 300:  return 'Poor'
        if v <= 400:  return 'Very Poor'
        return 'Severe'

    result = pd.DataFrame({
        'Date': t_dates,
        'AQI': blended.round(1),
        'AQI_Bucket': [classify_aqi(v) for v in blended],
        'City': target_city,
        'Type': 'Forecast'
    })
    return result


def forecast_all_cities(df, months_ahead=84):
    """Forecast all cities."""
    all_forecasts = []
    for city in CITIES:
        fc = stgnn_forecast(df, city, months_ahead)
        if not fc.empty:
            all_forecasts.append(fc)
    if all_forecasts:
        return pd.concat(all_forecasts, ignore_index=True)
    return pd.DataFrame()


if __name__ == "__main__":
    from preprocessing.data_cleaning import run as clean
    df = clean()
    fc = stgnn_forecast(df, 'Delhi', 84)
    print(fc.head())
    print(f"Forecast rows: {len(fc)}")