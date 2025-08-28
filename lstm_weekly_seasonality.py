#!/usr/bin/env python3
"""
lstm_weekly_seasonality.py

End-to-end example:
1.  Load an hourly time-series from a CSV with columns ``timestamp,value``.
2.  Decompose into trend + weekly (168-hour) seasonality + residual via STL.
3.  Train an LSTM on the hourly residuals.
4.  Forecast hourly residuals and re-add weekly seasonality
    to obtain the final forecast.

Usage
-----
$ python lstm_weekly_seasonality.py --csv path/to/hourly.csv \
                                    --forecast_horizon 168

The script saves a ``forecast.csv`` with timestamps, residual forecasts, and
final forecasts.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from statsmodels.tsa.seasonal import STL
from tensorflow import keras
from tensorflow.keras import layers


# -----------------------------------------------------------------------------
# Helper functions
# -----------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Weekly-seasonality LSTM forecast")
    parser.add_argument("--csv", required=True, type=Path, help="CSV with timestamp,value columns (hourly cadence)")
    parser.add_argument("--forecast_horizon", type=int, default=168, help="Number of hours to forecast")
    parser.add_argument("--look_back", type=int, default=168, help="Input window size (hours) for LSTM")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=32)
    return parser.parse_args()


def load_series(path: Path) -> pd.Series:
    """Load CSV into a clean hourly pandas Series (dtype float, DateTimeIndex)."""
    df = pd.read_csv(path, parse_dates=[0], infer_datetime_format=True, index_col=0)
    df.index = df.index.tz_localize(None)  # drop timezone if present
    df = df.sort_index()

    # Ensure hourly frequency by reindexing (forward-fill gaps)
    full_range = pd.date_range(start=df.index[0], end=df.index[-1], freq="H")
    df = df.reindex(full_range)
    df.iloc[:, 0] = df.iloc[:, 0].interpolate(limit_direction="both")
    series = df.iloc[:, 0].astype(float)
    series.name = "y"
    return series


def stl_decompose(series: pd.Series) -> Tuple[pd.Series, pd.Series]:
    """Return (seasonal, residual) where seasonal is 168-hour periodic."""
    stl = STL(series, period=168, robust=True)
    res = stl.fit()
    seasonal = res.seasonal
    residual = series - seasonal  # keep trend inside residual for simplicity
    return seasonal, residual


def create_supervised(dataset: np.ndarray, look_back: int) -> Tuple[np.ndarray, np.ndarray]:
    X, y = [], []
    for i in range(len(dataset) - look_back):
        X.append(dataset[i : i + look_back])
        y.append(dataset[i + look_back])
    X = np.array(X)
    y = np.array(y)
    return X[..., None], y  # add feature dimension


def build_lstm(input_shape: Tuple[int, int]) -> keras.Model:
    model = keras.Sequential(
        [
            layers.Input(shape=input_shape),
            layers.LSTM(64, activation="tanh"),
            layers.Dense(32, activation="relu"),
            layers.Dense(1),
        ]
    )
    model.compile(optimizer="adam", loss="mse")
    return model


def iterative_forecast(model: keras.Model, seed_seq: np.ndarray, n_steps: int) -> np.ndarray:
    """Iteratively predict n_steps ahead given the last look_back residuals."""
    preds = []
    window = seed_seq.copy()
    for _ in range(n_steps):
        pred = model.predict(window[None, ..., None], verbose=0)[0, 0]
        preds.append(pred)
        window = np.roll(window, -1)
        window[-1] = pred
    return np.array(preds)


# -----------------------------------------------------------------------------
# Main pipeline
# -----------------------------------------------------------------------------


def main():
    args = parse_args()

    # 1. Load series
    y = load_series(args.csv)
    print(f"Loaded {len(y)} hourly observations from {args.csv}")

    # 2. STL decomposition (weekly seasonality)
    seasonal, residual = stl_decompose(y)
    print("Performed STL decomposition → extracted weekly seasonality and residuals")

    # 3. Train-test split (last forecast_horizon portion for validation)
    train_size = len(residual) - args.forecast_horizon
    train_resid = residual.iloc[:train_size]
    test_resid = residual.iloc[train_size:]
    print(f"Train size: {len(train_resid)}, Test size (horizon): {len(test_resid)}")

    # 4. Scaling
    scaler = MinMaxScaler(feature_range=(-1, 1))
    train_scaled = scaler.fit_transform(train_resid.values.reshape(-1, 1)).flatten()
    test_scaled = scaler.transform(test_resid.values.reshape(-1, 1)).flatten()

    # 5. Supervised framing
    look_back = args.look_back
    X_train, y_train = create_supervised(train_scaled, look_back)
    print(f"Training samples: {X_train.shape[0]}")

    # 6. Build & train LSTM
    model = build_lstm((look_back, 1))
    history = model.fit(
        X_train,
        y_train,
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_split=0.1,
        verbose=1,
    )
    print("Model training complete")

    # 7. Forecast residuals iteratively
    seed = np.concatenate([train_scaled[-look_back :], test_scaled[:0]])  # last look_back points from train
    resid_forecast_scaled = iterative_forecast(model, seed, args.forecast_horizon)
    resid_forecast = scaler.inverse_transform(resid_forecast_scaled.reshape(-1, 1)).flatten()

    # 8. Add back seasonality
    # Build seasonality pattern (168-hour) from the most recent week of seasonal component
    last_week_seasonal = seasonal.iloc[-168:]
    pattern = last_week_seasonal.values  # length 168
    seasonal_forecast = np.array([pattern[i % 168] for i in range(args.forecast_horizon)])
    final_forecast = resid_forecast + seasonal_forecast

    # 9. Assemble forecast DataFrame
    future_index = pd.date_range(start=y.index[-1] + pd.Timedelta(hours=1), periods=args.forecast_horizon, freq="H")
    out = pd.DataFrame(
        {
            "residual_forecast": resid_forecast,
            "seasonality": seasonal_forecast,
            "final_forecast": final_forecast,
        },
        index=future_index,
    )

    out.to_csv("forecast.csv", index_label="timestamp")
    print("Forecast saved → forecast.csv")


if __name__ == "__main__":
    main()