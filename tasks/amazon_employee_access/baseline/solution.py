"""Baseline one-hot logistic regression for Amazon Employee Access Challenge."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder


REG_C = 1.0
TARGET = "ACTION"
FEATURE_COLUMNS = [
    "RESOURCE",
    "MGR_ID",
    "ROLE_ROLLUP_1",
    "ROLE_ROLLUP_2",
    "ROLE_DEPTNAME",
    "ROLE_TITLE",
    "ROLE_FAMILY_DESC",
    "ROLE_FAMILY",
    "ROLE_CODE",
]


def fit_and_predict(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Fit one-hot logistic regression and return predicted approval probabilities P(ACTION=1)."""
    encoder = OneHotEncoder(handle_unknown="ignore")
    x_train = encoder.fit_transform(train_df[FEATURE_COLUMNS])
    y_train = train_df[TARGET].to_numpy(dtype=np.int64)

    model = LogisticRegression(C=REG_C, max_iter=1000, solver="lbfgs")
    model.fit(x_train, y_train)

    def predict(frame: pd.DataFrame) -> np.ndarray:
        if frame.empty:
            return np.empty(0, dtype=np.float64)
        x = encoder.transform(frame[FEATURE_COLUMNS])
        return model.predict_proba(x)[:, 1].astype(np.float64)

    return predict(val_df), predict(test_df) if test_df is not None else None
