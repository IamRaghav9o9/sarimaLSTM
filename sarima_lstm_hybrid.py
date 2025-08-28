#!/usr/bin/env python3
"""sarima_lstm_hybrid.py

Hybrid forecasting combining a SARIMA model (linear, seasonal) and an LSTM
(neural) for residuals.

Pipeline
--------
1.  Load an hourly series (CSV: ``timestamp,value``).
2.  Fit a SARIMA/SARIMAX model to capture linear + seasonal structure.
3.  Obtain in-sample SARIMA predictions ⟹ residuals.
4.  Train an LSTM on residuals.
5.  Forecast horizon *h*:
      final_forecast = sarima_forecast + lstm_residual_forecast

Example
-------
$ python sarima_lstm_hybrid.py --csv my_hourly.csv \
                               --sarima_order 1 0 1 \
                               --sarima_seasonal 1 0 1 168 \
                               --forecast_horizon 168

Outputs ``hybrid_forecast.csv``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple, List

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX
from tensorflow import keras
from tensorflow.keras import layers

# -----------------------------------------------------------------------------
# CLI & helpers
# -----------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SARIMA + LSTM hybrid forecaster")
    p.add_argument("--csv", type=Path, required=True, help="CSV with timestamp,value (hourly)")
    p.add_argument("--sarima_order", nargs=3, type=int, default=[1, 0, 1], metavar=("p", "d", "q"))
    p.add_argument("--sarima_seasonal", nargs=4, type=int, default=[1, 0, 1, 168], metavar=("P", "D", "Q", "s"))
    p.add_argument("--forecast_horizon", type=int, default=168)
    p.add_argument("--look_back", type=int, default=168)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=32)
    return p.parse_args()


def load_hourly(path: Path) -> pd.Series:
    df = pd.read_csv(path, parse_dates=[0], index_col=0)
    df.index = df.index.tz_localize(None)
    df = df.sort_index()
    full_idx = pd.date_range(df.index[0], df.index[-1], freq="H")
    df = df.reindex(full_idx)
    df.iloc[:, 0] = df.iloc[:, 0].interpolate(limit_direction="both")
    return df.iloc[:, 0].astype(float).rename("y")


def create_supervised(arr: np.ndarray, look_back: int) -> Tuple[np.ndarray, np.ndarray]:
    X, y = [], []
    for i in range(len(arr) - look_back):
        X.append(arr[i : i + look_back])
        y.append(arr[i + look_back])
    return np.asarray(X)[..., None], np.asarray(y)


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


def iterative_predict(model: keras.Model, seed: np.ndarray, n_steps: int) -> np.ndarray:
    preds: List[float] = []
    window = seed.copy()
    for _ in range(n_steps):
        yhat = model.predict(window[None, ..., None], verbose=0)[0, 0]
        preds.append(yhat)
        window = np.roll(window, -1)
        window[-1] = yhat
    return np.asarray(preds)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    args = parse_args()

    y = load_hourly(args.csv)
    print(f"Loaded {len(y)} hourly points")

    p, d, q = args.sarima_order
    P, D, Q, s = args.sarima_seasonal

    # Fit SARIMA
    print(f"Fitting SARIMA({p},{d},{q}) x ({P},{D},{Q},{s})")
    sarima = SARIMAX(
        y,
        order=(p, d, q),
        seasonal_order=(P, D, Q, s),
        enforce_stationarity=False,
        enforce_invertibility=False,
    ).fit(disp=False)

    # In-sample SARIMA predictions and residuals
    sarima_fitted = sarima.fittedvalues
    residuals = y - sarima_fitted

    # Train-test split
    h = args.forecast_horizon
    train_residuals = residuals.iloc[:-h]
    test_residuals = residuals.iloc[-h:]

    # Scale residuals
    scaler = MinMaxScaler(feature_range=(-1, 1))
    train_scaled = scaler.fit_transform(train_residuals.values.reshape(-1, 1)).flatten()

    # Supervised samples
    look_back = args.look_back
    X_train, y_train = create_supervised(train_scaled, look_back)
    print(f"Train samples for LSTM: {X_train.shape[0]}")

    # Build + train LSTM
    model = build_lstm((look_back, 1))
    model.fit(
        X_train,
        y_train,
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_split=0.1,
        verbose=1,
    )

    # Forecast horizon with SARIMA
    sarima_forecast = sarima.get_forecast(steps=h).predicted_mean

    # Forecast residuals with LSTM
    seed_seq = train_scaled[-look_back:]
    resid_forecast_scaled = iterative_predict(model, seed_seq, h)
    resid_forecast = scaler.inverse_transform(resid_forecast_scaled.reshape(-1, 1)).flatten()

    # Final forecast
    hybrid_forecast = sarima_forecast.values + resid_forecast

    future_index = pd.date_range(start=y.index[-1] + pd.Timedelta(hours=1), periods=h, freq="H")
    out = pd.DataFrame(
        {
            "sarima": sarima_forecast.values,
            "residual_lstm": resid_forecast,
            "hybrid": hybrid_forecast,
        },
        index=future_index,
    )
    out.to_csv("hybrid_forecast.csv", index_label="timestamp")
    print("Saved hybrid forecast → hybrid_forecast.csv")


if __name__ == "__main__":
    main()