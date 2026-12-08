"""
Data Cleaning for STGNN Pollution Project
"""
import pandas as pd
import numpy as np
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.config import RAW_DATA_FILE, CLEANED_DATA_FILE, POLLUTANTS


def load_raw_data():
    df = pd.read_csv(RAW_DATA_FILE)
    df['Date'] = pd.to_datetime(df['Date'])
    return df


def clean_data(df):
    # Drop rows where ALL pollutant columns are NaN
    df = df.dropna(subset=POLLUTANTS, how='all')

    # Fill missing pollutant values with city-level median
    for col in POLLUTANTS:
        df[col] = df.groupby('City')[col].transform(lambda x: x.fillna(x.median()))
        df[col] = df[col].fillna(df[col].median())

    # Compute AQI from PM2.5 if missing
    if 'AQI' in df.columns:
        # Use a linear approximation for missing AQI based on PM2.5
        pm_mean = df['PM2.5'].mean()
        pm_std = df['PM2.5'].std()
        mask = df['AQI'].isna() & df['PM2.5'].notna()
        df.loc[mask, 'AQI'] = (df.loc[mask, 'PM2.5'] / pm_mean) * df['AQI'].median()
        df['AQI'] = df['AQI'].fillna(df.groupby('City')['AQI'].transform('median'))
        df['AQI'] = df['AQI'].clip(lower=0)

    # Classify AQI_Bucket
    def classify(aqi):
        if pd.isna(aqi): return 'Unknown'
        if aqi <= 50:    return 'Good'
        if aqi <= 100:   return 'Satisfactory'
        if aqi <= 200:   return 'Moderate'
        if aqi <= 300:   return 'Poor'
        if aqi <= 400:   return 'Very Poor'
        return 'Severe'

    df['AQI_Bucket'] = df['AQI'].apply(classify)

    # Add time features
    df['Year']  = df['Date'].dt.year
    df['Month'] = df['Date'].dt.month
    df['Day']   = df['Date'].dt.day
    df['DayOfYear'] = df['Date'].dt.dayofyear

    df = df.sort_values(['City', 'Date']).reset_index(drop=True)
    return df


def save_cleaned(df):
    os.makedirs(os.path.dirname(CLEANED_DATA_FILE), exist_ok=True)
    df.to_csv(CLEANED_DATA_FILE, index=False)
    print(f"Saved cleaned data: {CLEANED_DATA_FILE} ({len(df)} rows)")


def run():
    print("Loading raw data...")
    df = load_raw_data()
    print(f"Raw shape: {df.shape}")
    df = clean_data(df)
    print(f"Cleaned shape: {df.shape}")
    save_cleaned(df)
    return df


if __name__ == "__main__":
    run()
