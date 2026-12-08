#!/bin/bash
# Run the STGNN Pollution Dashboard

echo "================================================="
echo "  🌫️  STGNN Pollution Dashboard"
echo "  Spatiotemporal Graph Neural Network"
echo "  India Air Quality · 2015-2027"
echo "================================================="

# Install dependencies if needed
echo "📦 Installing dependencies..."
pip install -q -r requirements.txt

echo "🚀 Starting dashboard..."
echo "   Open: http://localhost:8501"
echo ""

# From inside the stgnn-project folder:
streamlit run dashboard/app.py \
  --theme.base dark \
  --theme.primaryColor "#00d4ff" \
  --theme.backgroundColor "#0a0e1a" \
  --theme.secondaryBackgroundColor "#111827" \
  --theme.textColor "#e2e8f0"
