"""
Configuration file for STGNN Pollution Project
"""

import os

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")
MODELS_DIR = os.path.join(BASE_DIR, "models")

# Data Files
RAW_DATA_FILE = os.path.join(RAW_DATA_DIR, "pollution_data.csv")
CLEANED_DATA_FILE = os.path.join(PROCESSED_DATA_DIR, "cleaned_data.csv")
GRAPH_DATA_FILE = os.path.join(PROCESSED_DATA_DIR, "graph_data.pt")
TIME_SERIES_FILE = os.path.join(PROCESSED_DATA_DIR, "time_series.pkl")

# Model Files
SCALER_FILE = os.path.join(MODELS_DIR, "scaler.pkl")
MODEL_FILE = os.path.join(MODELS_DIR, "stgnn_model.pt")

# Cities in dataset
CITIES = [
    'Ahmedabad', 'Aizawl', 'Amaravati', 'Amritsar', 'Bengaluru',
    'Bhopal', 'Brajrajnagar', 'Chandigarh', 'Chennai', 'Coimbatore',
    'Delhi', 'Ernakulam', 'Gurugram', 'Guwahati', 'Hyderabad',
    'Jaipur', 'Jorapokhar', 'Kochi', 'Kolkata', 'Lucknow',
    'Mumbai', 'Patna', 'Shillong', 'Talcher', 'Thiruvananthapuram',
    'Visakhapatnam'
]

# Approximate city coordinates (lat, lon)
CITY_COORDS = {
    'Ahmedabad':         (23.0225, 72.5714),
    'Aizawl':            (23.7307, 92.7173),
    'Amaravati':         (16.5062, 80.6480),
    'Amritsar':          (31.6340, 74.8723),
    'Bengaluru':         (12.9716, 77.5946),
    'Bhopal':            (23.2599, 77.4126),
    'Brajrajnagar':      (21.8248, 83.9188),
    'Chandigarh':        (30.7333, 76.7794),
    'Chennai':           (13.0827, 80.2707),
    'Coimbatore':        (11.0168, 76.9558),
    'Delhi':             (28.6139, 77.2090),
    'Ernakulam':         (9.9312,  76.2673),
    'Gurugram':          (28.4595, 77.0266),
    'Guwahati':          (26.1445, 91.7362),
    'Hyderabad':         (17.3850, 78.4867),
    'Jaipur':            (26.9124, 75.7873),
    'Jorapokhar':        (23.7000, 86.4200),
    'Kochi':             (9.9312,  76.2673),
    'Kolkata':           (22.5726, 88.3639),
    'Lucknow':           (26.8467, 80.9462),
    'Mumbai':            (19.0760, 72.8777),
    'Patna':             (25.5941, 85.1376),
    'Shillong':          (25.5788, 91.8933),
    'Talcher':           (20.9500, 85.2333),
    'Thiruvananthapuram':(8.5241,  76.9366),
    'Visakhapatnam':     (17.6868, 83.2185),
}

# AQI Buckets and colors
AQI_BUCKETS = {
    'Good':         {'range': (0, 50),   'color': '#00e400', 'text': 'Good'},
    'Satisfactory': {'range': (51, 100), 'color': '#92d050', 'text': 'Satisfactory'},
    'Moderate':     {'range': (101, 200),'color': '#ffff00', 'text': 'Moderate'},
    'Poor':         {'range': (201, 300),'color': '#ff7e00', 'text': 'Poor'},
    'Very Poor':    {'range': (301, 400),'color': '#ff0000', 'text': 'Very Poor'},
    'Severe':       {'range': (401, 500),'color': '#99004c', 'text': 'Severe'},
}

AQI_COLORS = {
    'Good':         '#00e400',
    'Satisfactory': '#92d050',
    'Moderate':     '#ffff00',
    'Poor':         '#ff7e00',
    'Very Poor':    '#ff0000',
    'Severe':       '#7e0023',
}

# Pollutants
POLLUTANTS = ['PM2.5', 'PM10', 'NO', 'NO2', 'NOx', 'NH3', 'CO', 'SO2', 'O3', 'Benzene', 'Toluene', 'Xylene']
TARGET_COL = 'AQI'

# STGNN Hyperparameters
STGNN_CONFIG = {
    'in_channels': 12,
    'hidden_channels': 64,
    'out_channels': 1,
    'num_layers': 3,
    'seq_len': 30,
    'pred_len': 7,
    'learning_rate': 0.001,
    'epochs': 50,
    'batch_size': 32,
    'dropout': 0.2,
}

# Date range
START_YEAR = 2015
END_YEAR = 2020
PREDICT_UNTIL = 2027

MONTHS = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
