# StockWise AI — Hackathon MVP

AI-powered inventory intelligence and demand forecasting prototype.

## Run locally
1. Install Python 3.10 or newer.
2. Open a terminal in this folder.
3. Create and activate a virtual environment (optional but recommended).
4. Install dependencies:
   `pip install -r requirements.txt`
5. Start the app:
   `streamlit run app.py`

## Optional Gemini summary
Set an environment variable named `GEMINI_API_KEY` before starting the app:
- Windows PowerShell: `$env:GEMINI_API_KEY="YOUR_KEY"`
- macOS/Linux: `export GEMINI_API_KEY="YOUR_KEY"`

The Gemini feature is optional. The forecasting, risk assessment, anomaly detection and reorder logic work without it.

## CSV format
Required columns:
- date (YYYY-MM-DD)
- product
- units_sold
- stock_on_hand
- unit_cost
- lead_time_days

A synthetic sample dataset is provided at `data/sample_sales.csv`.

## Methodology
- Forecast baseline: blend of the recent 14-day average with a linear trend fitted over the latest 28 days.
- Stock risk: compares on-hand stock with demand during supplier lead time plus safety stock.
- Safety stock: 1.65 × recent daily demand standard deviation × square root of lead time.
- Reorder quantity: targets approximately 30 days of coverage after supplier lead time.

This is a hackathon decision-support prototype, not a production inventory system. Validate forecasts against a held-out historical period before operational use. Demo data is synthetic and must not be represented as measured business results.
