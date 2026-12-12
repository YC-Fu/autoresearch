"""Baseline ordinal risk regressor for Prudential Life Insurance Assessment."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor


PREDICTION_SCALE = 1.0
DROP_COLUMNS = ("Id", "Response")


def encode_features(
    frame: pd.DataFrame,
    product_info_2_map: dict[object, int],
    feature_columns: list[str],
) -> np.ndarray:
    work = frame[feature_columns].copy()
    work["Product_Info_2"] = work["Product_Info_2"].map(product_info_2_map).fillna(-1).astype(np.float32)
    return work.to_numpy(dtype=np.float32, copy=False)


def fit_and_predict(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Fit on training applicants and return continuous/ordinal Response predictions in [1, 8]."""
    feature_columns = [col for col in train_df.columns if col not in DROP_COLUMNS]
    categories = sorted(train_df["Product_Info_2"].dropna().unique().tolist())
    product_info_2_map = {value: index for index, value in enumerate(categories)}

    x_train = encode_features(train_df, product_info_2_map, feature_columns)
    y_train = train_df["Response"].to_numpy(dtype=np.float64)

    model = HistGradientBoostingRegressor(
        max_iter=100,
        max_leaf_nodes=31,
        learning_rate=0.08,
        min_samples_leaf=30,
        random_state=42,
    )
    model.fit(x_train, y_train)

    def predict(frame: pd.DataFrame) -> np.ndarray:
        if frame.empty:
            return np.empty(0, dtype=np.float64)
        x = encode_features(frame, product_info_2_map, feature_columns)
        raw = PREDICTION_SCALE * model.predict(x)
        return np.clip(raw, 1.0, 8.0)

    return predict(val_df), predict(test_df) if test_df is not None else None
