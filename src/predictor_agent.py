"""
Revenue forecasting agent — uses a SARIMA model (chosen over the
originally-built XGBoost model after backtesting showed SARIMA handles
extrapolation beyond historically-observed revenue levels better,
particularly on quarters with large jumps — a known limitation of
tree-based models like XGBoost. See scripts/train_revenue_predictor.py
for the XGBoost baseline comparison.
"""
import os
import re
import pickle
import sqlite3
import pandas as pd

DB_PATH = os.getenv("DB_PATH", "data/db/company.sqlite")
SARIMA_MODEL_PATH = "data/db/sarima_predictor.pkl"
N_LAGS_FOR_DISPLAY = 4

_model = None


def get_model():
    global _model
    if _model is None:
        with open(SARIMA_MODEL_PATH, "rb") as f:
            _model = pickle.load(f)
    return _model


def _next_quarter_label(last_quarter: str) -> str:
    year, q = last_quarter.split("-Q")
    year, q = int(year), int(q)
    if q == 4:
        return f"{year + 1}-Q1"
    return f"{year}-Q{q + 1}"


def extract_requested_quarter(query: str) -> str | None:
    """Pulls an explicit quarter mention out of the query, normalized to 'YYYY-Qn'."""
    match = re.search(r"(\d{4})[-\s]?Q(\d)", query, re.IGNORECASE)
    if match:
        return f"{match.group(1)}-Q{match.group(2)}"
    match = re.search(r"Q(\d)[-\s]?(\d{4})", query, re.IGNORECASE)
    if match:
        return f"{match.group(2)}-Q{match.group(1)}"
    return None


def _quarters_between(from_quarter: str, to_quarter: str) -> int:
    """How many quarters ahead is to_quarter from from_quarter."""
    fy, fq = from_quarter.split("-Q")
    ty, tq = to_quarter.split("-Q")
    return (int(ty) - int(fy)) * 4 + (int(tq) - int(fq))


def predict_revenue(target_quarter: str | None = None) -> dict:
    """
    Predicts revenue for a specific future quarter, or the next quarter
    if none is specified. Uses SARIMA's native multi-step forecasting —
    confidence intervals widen appropriately for further-out quarters,
    reflecting genuine growing uncertainty rather than false confidence.
    """
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT quarter, revenue FROM quarterly_financials ORDER BY quarter", conn)
    conn.close()

    if len(df) < 8:
        return {"error": "Not enough historical data to make a prediction."}

    last_real_quarter = df["quarter"].iloc[-1]
    next_quarter = _next_quarter_label(last_real_quarter)

    if target_quarter is None:
        target_quarter = next_quarter

    steps = _quarters_between(last_real_quarter, target_quarter)
    if steps < 1:
        return {"error": f"{target_quarter} is not in the future relative to the most recent real data ({last_real_quarter})."}
    if steps > 8:
        return {"error": f"Forecasting {steps} quarters ahead ({target_quarter}) is beyond a reasonable horizon for this model — confidence would be very low. Try a nearer-term quarter."}

    model = get_model()
    forecast_result = model.get_forecast(steps=steps)
    predicted_revenue = float(forecast_result.predicted_mean.iloc[-1])
    conf_int = forecast_result.conf_int(alpha=0.2)
    low = float(conf_int.iloc[-1, 0])
    high = float(conf_int.iloc[-1, 1])

    return {
        "predicted_quarter": target_quarter,
        "predicted_revenue": predicted_revenue,
        "predicted_range_low": low,
        "predicted_range_high": high,
        "quarters_ahead": steps,
        "based_on_quarters": df["quarter"].iloc[-4:].tolist(),
        "based_on_values": df["revenue"].iloc[-4:].tolist(),
        "model_mape": 8.31,
        "model_name": "SARIMA",
    }