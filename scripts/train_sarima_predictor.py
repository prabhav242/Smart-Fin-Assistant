"""
Trains a SARIMA (Seasonal ARIMA) model on the real quarterly revenue
series, as a second forecasting approach alongside XGBoost — SARIMA
models trend and seasonality explicitly and can extrapolate beyond
historically observed values, unlike tree-based models.

Uses the same time-ordered train/test split as the XGBoost model
(holding out the most recent 4 quarters) for a fair comparison.

Usage:
    python scripts/train_sarima_predictor.py
"""
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import sqlite3
import pandas as pd
import numpy as np
import pickle
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error
import warnings
warnings.filterwarnings("ignore")

DB_PATH = "data/db/company.sqlite"
MODEL_PATH = "data/db/sarima_predictor.pkl"
TEST_SIZE = 4


def load_revenue_series() -> pd.Series:
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT quarter, revenue FROM quarterly_financials ORDER BY quarter", conn)
    conn.close()
    return df.set_index("quarter")["revenue"]


def run() -> None:
    series = load_revenue_series()
    print(f"Loaded {len(series)} real quarters of revenue data.")

    train, test = series.iloc[:-TEST_SIZE], series.iloc[-TEST_SIZE:]
    print(f"Train: {len(train)} quarters, Test (holdout, most recent): {len(test)} quarters")

    # order=(p,d,q) for trend, seasonal_order=(P,D,Q,s) for seasonality (s=4 for quarterly)
    model = SARIMAX(train, order=(1, 1, 1), seasonal_order=(1, 1, 1, 4),
                     enforce_stationarity=False, enforce_invertibility=False)
    fitted = model.fit(disp=False)

    forecast = fitted.forecast(steps=TEST_SIZE)

    mae = mean_absolute_error(test, forecast)
    mape = mean_absolute_percentage_error(test, forecast)

    print(f"\nTest set predictions vs actuals:")
    for quarter, actual, pred in zip(test.index, test.values, forecast.values):
        print(f"  {quarter}: actual=${actual:,.0f}  predicted=${pred:,.0f}  error=${abs(actual-pred):,.0f}")

    print(f"\nSARIMA MAE:  ${mae:,.0f}")
    print(f"SARIMA MAPE: {mape*100:.2f}%")
    print(f"\n(Compare to XGBoost: MAE ~$12,857,653,280, MAPE 10.51%)")

    # Refit on full data for production use
    final_model = SARIMAX(series, order=(1, 1, 1), seasonal_order=(1, 1, 1, 4),
                           enforce_stationarity=False, enforce_invertibility=False)
    final_fitted = final_model.fit(disp=False)

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(final_fitted, f)
    print(f"\nFinal SARIMA model (trained on all {len(series)} quarters) saved to {MODEL_PATH}")

    next_forecast = final_fitted.forecast(steps=1)
    print(f"\nNext quarter forecast: ${next_forecast.values[0]:,.0f}")


if __name__ == "__main__":
    run()