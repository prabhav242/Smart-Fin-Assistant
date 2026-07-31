"""
Revenue forecasting agent — loads the trained XGBoost model and
predicts next-quarter revenue using the most recent real quarters
as lag features.
"""
import os
import sqlite3
import numpy as np
import xgboost as xgb
import pandas as pd
import re

DB_PATH = os.getenv("DB_PATH", "data/db/company.sqlite")
MODEL_PATH = "data/db/revenue_predictor.json"
N_LAGS = 4

_model = None


def get_model() -> xgb.Booster:
    global _model
    if _model is None:
        _model = xgb.Booster()
        _model.load_model(MODEL_PATH)
    return _model

import re

def extract_requested_quarter(query: str) -> str | None:
    """
    Tries to pull an explicit quarter mention out of the query, normalized
    to 'YYYY-Qn'. Returns None if no specific quarter is mentioned (e.g.
    a generic "predict next quarter" question).
    """
    match = re.search(r"(\d{4})[-\s]?Q(\d)", query, re.IGNORECASE)
    if match:
        return f"{match.group(1)}-Q{match.group(2)}"

    match = re.search(r"Q(\d)[-\s]?(\d{4})", query, re.IGNORECASE)
    if match:
        return f"{match.group(2)}-Q{match.group(1)}"

    return None

def _next_quarter_label(last_quarter: str) -> str:
    year, q = last_quarter.split("-Q")
    year, q = int(year), int(q)
    if q == 4:
        return f"{year + 1}-Q1"
    return f"{year}-Q{q + 1}"


def predict_next_quarter_revenue() -> dict:
    """
    Predicts revenue for the quarter immediately following the most
    recent real data available. Returns the prediction alongside the
    real historical quarters used as input, for transparency.
    """
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(
        "SELECT quarter, revenue FROM quarterly_financials ORDER BY quarter", conn
    )
    conn.close()

    if len(df) < N_LAGS:
        return {"error": "Not enough historical data to make a prediction."}

    last_row = df.iloc[-1]
    next_quarter = _next_quarter_label(last_row["quarter"])
    next_quarter_num = int(next_quarter.split("-Q")[1])
    next_quarter_index = len(df)

    lags = df["revenue"].iloc[-N_LAGS:].values[::-1]  # most recent first: lag_1, lag_2, lag_3, lag_4
    feature_row = {
        "quarter_num": next_quarter_num,
        "quarter_index": next_quarter_index,
        "revenue_lag_1": lags[0],
        "revenue_lag_2": lags[1],
        "revenue_lag_3": lags[2],
        "revenue_lag_4": lags[3],
    }

    feature_cols = ["quarter_num", "quarter_index", "revenue_lag_1", "revenue_lag_2", "revenue_lag_3", "revenue_lag_4"]
    X = pd.DataFrame([feature_row])[feature_cols]

    model = get_model()
    dmatrix = xgb.DMatrix(X)
    prediction = float(model.predict(dmatrix)[0])

    prediction = float(model.predict(dmatrix)[0])
    mape = 10.51  # from your backtest — update if you retrain
    error_margin = prediction * (mape / 100)

    return {
        "predicted_quarter": next_quarter,
        "predicted_revenue": prediction,
        "predicted_range_low": prediction - error_margin,
        "predicted_range_high": prediction + error_margin,
        "based_on_quarters": df["quarter"].iloc[-N_LAGS:].tolist(),
        "based_on_values": df["revenue"].iloc[-N_LAGS:].tolist(),
        "model_mape": mape,
    }