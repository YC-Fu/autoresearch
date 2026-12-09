"""Estimate total time from the observed trajectory prefix."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor


PREDICTION_SCALE = 1.0


def features(frame: pd.DataFrame, lengths: np.ndarray) -> np.ndarray:
    points = np.array([
        [*polyline[0], *polyline[length - 1]] if length else [np.nan] * 4
        for polyline, length in zip(frame["POLYLINE"], lengths, strict=True)
    ]).reshape(-1, 4)
    time = pd.to_datetime(frame["TIMESTAMP"], unit="s", utc=True).dt.tz_convert("Europe/Lisbon")
    displacement = np.hypot(points[:, 2] - points[:, 0], points[:, 3] - points[:, 1])
    return np.column_stack([lengths, time.dt.hour, time.dt.dayofweek,
                            frame["CALL_TYPE"].map({"A": 0, "B": 1, "C": 2}),
                            frame["ORIGIN_STAND"], points, displacement])


def fit_and_predict(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Fit on completed trips and return predictions in seconds, in input row order."""
    if len(train_df) > 150_000:
        train_df = train_df.sample(n=150_000, random_state=8)
    full = train_df["POLYLINE"].map(len).to_numpy()
    rng = np.random.default_rng(8)
    lengths = rng.integers(1, full + 1)
    model = HistGradientBoostingRegressor(max_iter=56, max_leaf_nodes=23, random_state=8)
    model.fit(features(train_df, lengths), np.log1p(train_df["TRAVEL_TIME"].to_numpy()))

    def predict(frame: pd.DataFrame) -> np.ndarray:
        if frame.empty:
            return np.empty(0)
        prefixes = frame["POLYLINE"].map(len).to_numpy()
        elapsed = np.maximum(0, prefixes - 1) * 15
        estimates = PREDICTION_SCALE * np.expm1(model.predict(features(frame, prefixes)))
        return np.maximum(elapsed, estimates)

    return predict(val_df), predict(test_df) if test_df is not None else None
