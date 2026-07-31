"""
Trains an XGBoost model to forecast next-quarter revenue using lag
features from the real historical quarterly revenue series.

Uses a time-ordered train/test split (NOT random) — holding out the
most recent 4 quarters as a test set — since random splitting would
leak future information into training for a time-series problem.

Usage:
    python scripts/train_revenue_predictor.py
"""
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import sqlite3
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error

DB_PATH = "data/db/company.sqlite"
MODEL_PATH = "data/db/revenue_predictor.json"
N_LAGS = 4
TEST_SIZE = 4  # holdout: most recent 4 quarters


def load_revenue_series() -> pd.DataFrame:
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT quarter, revenue FROM quarterly_financials ORDER BY quarter", conn)
    conn.close()
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["quarter_num"] = df["quarter"].str.extract(r"Q(\d)").astype(int)
    df["quarter_index"] = range(len(df))

    for lag in range(1, N_LAGS + 1):
        df[f"revenue_lag_{lag}"] = df["revenue"].shift(lag)

    df = df.dropna().reset_index(drop=True)
    return df


def run() -> None:
    df = load_revenue_series()
    print(f"Loaded {len(df)} real quarters of revenue data.")

    df = engineer_features(df)
    print(f"{len(df)} rows remain after creating {N_LAGS} lag features (first {N_LAGS} quarters dropped).")

    feature_cols = ["quarter_num", "quarter_index"] + [f"revenue_lag_{i}" for i in range(1, N_LAGS + 1)]
    X = df[feature_cols]
    y = df["revenue"]

    X_train, X_test = X.iloc[:-TEST_SIZE], X.iloc[-TEST_SIZE:]
    y_train, y_test = y.iloc[:-TEST_SIZE], y.iloc[-TEST_SIZE:]

    print(f"Train: {len(X_train)} quarters, Test (holdout, most recent): {len(X_test)} quarters")

    model = xgb.XGBRegressor(
        n_estimators=100, max_depth=3, learning_rate=0.1, random_state=42
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    mape = mean_absolute_percentage_error(y_test, preds)

    print(f"\nTest set predictions vs actuals:")
    for quarter, actual, pred in zip(df["quarter"].iloc[-TEST_SIZE:], y_test, preds):
        print(f"  {quarter}: actual=${actual:,.0f}  predicted=${pred:,.0f}  error=${abs(actual-pred):,.0f}")

    print(f"\nMAE:  ${mae:,.0f}")
    print(f"MAPE: {mape*100:.2f}%")

    print("\nFeature importances:")
    for feat, imp in sorted(zip(feature_cols, model.feature_importances_), key=lambda x: -x[1]):
        print(f"  {feat}: {imp:.3f}")

    # Retrain on ALL data (including the holdout) for the actual production model
    final_model = xgb.XGBRegressor(n_estimators=100, max_depth=3, learning_rate=0.1, random_state=42)
    final_model.fit(X, y)
    final_model.get_booster().save_model(MODEL_PATH)
    print(f"\nFinal model (trained on all {len(df)} quarters) saved to {MODEL_PATH}")


if __name__ == "__main__":
    run()