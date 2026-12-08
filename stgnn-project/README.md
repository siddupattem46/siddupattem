# 🌫️ STGNN Pollution Propagation Modeling Dashboard

A full-featured **Spatiotemporal Graph Neural Network (STGNN)** dashboard for analyzing and forecasting air pollution across 26 Indian cities (2015–2027).

---

## 📁 Project Structure

```
stgnn-project/
├── data/
│   ├── raw/pollution_data.csv          # Original dataset
│   └── processed/                      # Cleaned & graph data
├── models/
│   ├── forecast_model.py               # STGNN-inspired forecast engine
│   └── ...
├── preprocessing/
│   ├── data_cleaning.py                # Cleaning pipeline
│   └── graph_builder.py               # City adjacency graph
├── dashboard/
│   ├── app.py                          # Main Streamlit app ⭐
│   ├── pages/
│   │   ├── overview.py                 # STGNN graph map + city ranking
│   │   ├── city_analysis.py            # Per-city deep dive
│   │   ├── monthly_trends.py           # Seasonal & monthly analysis
│   │   ├── predictions.py              # 2020-2027 STGNN forecast
│   │   └── risk_map.py                 # Geospatial danger classification
│   └── components/
│       ├── charts.py                   # All Plotly chart functions
│       ├── maps.py                     # Geospatial graph maps
│       └── metrics.py                  # AQI metric components
└── utils/
    └── config.py                       # All constants and settings
```

---

## 🚀 Quick Start

```bash
cd stgnn-project
chmod +x run_dashboard.sh
./run_dashboard.sh
```

Or manually:
```bash
pip install -r requirements.txt
streamlit run dashboard/app.py
```

Open your browser at: **http://localhost:8501**

---

## 📊 Dashboard Pages

| Page | Description |
|------|-------------|
| 🌐 **Overview** | STGNN spatial graph map over India, city AQI comparison, multi-city yearly trends |
| 🏙️ **City Analysis** | Per-city AQI trend + STGNN forecast, monthly heatmap, pollutant breakdown, radar chart |
| 📅 **Monthly Trends** | Seasonal patterns, monthly box plots, all-city heatmaps, seasonal summary table |
| 🔮 **Predictions** | STGNN forecast 2020–2027, monthly forecast table, 2027 prediction bar chart |
| ⚠️ **Risk Map** | Geospatial bubble risk map, city danger classification, alert summary |

---

## 🤖 STGNN Model

The forecast engine uses:
- **Spatial component**: Haversine-distance adjacency matrix over 26 city nodes
- **Temporal component**: Linear trend + seasonal decomposition per city
- **Graph blending**: 70% local city trend + 30% weighted graph-neighbour influence
- **Forecast horizon**: Monthly predictions from 2020 to 2027

---

## 📦 Dataset

- **Cities**: 26 major Indian cities
- **Period**: 2015-01-01 to 2020-07-01 (daily)
- **Features**: PM2.5, PM10, NO, NO2, NOx, NH3, CO, SO2, O3, Benzene, Toluene, Xylene, AQI

---

## 🎨 AQI Scale

| Category | AQI Range | Status |
|----------|-----------|--------|
| 🟢 Good | 0 – 50 | Safe for everyone |
| 🟡 Satisfactory | 51 – 100 | Minor issues for sensitive groups |
| 🟠 Moderate | 101 – 200 | Sensitive individuals may be affected |
| 🔴 Poor | 201 – 300 | Breathing discomfort for most |
| 🔴 Very Poor | 301 – 400 | Serious health effects |
| 🟣 Severe | > 400 | Hazardous — avoid outdoor exposure |
