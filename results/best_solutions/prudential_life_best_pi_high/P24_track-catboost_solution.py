"""Multiclass CatBoost model for Prudential Life Insurance Assessment."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from catboost.utils import get_gpu_device_count
from lightgbm import LGBMRegressor
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import OneHotEncoder, SplineTransformer


PRODUCT_CODE = "Product_Info_2"
CODED_COLUMNS = (
    "Product_Info_3",
    "Employment_Info_2",
    "InsuredInfo_1",
    "InsuredInfo_3",
    "Insurance_History_4",
    "Insurance_History_7",
    "Insurance_History_8",
    "Insurance_History_9",
    "Medical_History_2",
)
PRODUCT_PARTS = ("Product_Info_2_letter", "Product_Info_2_digit")
MEDICAL_NUMERIC = tuple(f"Medical_History_{i}" for i in (1, 10, 15, 24, 32))
MEDICAL_SCORES = ("medical_low_response_score", "medical_high_response_score")
ORDINAL_SCORE = "application_ordinal_score"
NONLINEAR_MEDICAL_SCORE = "medical_nonlinear_ordinal_score"
CONTINUOUS_CONTEXT = ["BMI", "Ins_Age", "Product_Info_4"]
ONE_HOT_LIMIT = 32


def medical_design(frame, history_columns, keyword_columns, encoder):
    history = encoder.transform(frame[history_columns])
    keywords = frame[keyword_columns].fillna(0).to_numpy(dtype=np.float64)
    recorded = frame[list(MEDICAL_NUMERIC)].notna().to_numpy(dtype=np.float64)
    return hstack((history, keywords, recorded), format="csr")


def nonlinear_medical_design(frame, medical, keyword_columns):
    numeric_history = frame[list(MEDICAL_NUMERIC)].to_numpy(dtype=np.float64)
    keyword_count = frame[keyword_columns].sum(axis=1).to_numpy(dtype=np.float64)
    return hstack((medical, csr_matrix(np.column_stack((numeric_history, keyword_count)))), format="csr")


def ordinal_design(frame, medical, splines, context_medians, product_encoder):
    context = frame[CONTINUOUS_CONTEXT]
    basis = splines.transform(context.fillna(context_medians))
    bmi, age, _ = np.split(basis, 3, axis=1)
    bmi_by_age = (bmi[:, :, None] * age[:, None, :]).reshape(len(frame), bmi.shape[1] * age.shape[1])
    product = product_encoder.transform(frame[[PRODUCT_CODE]])
    return hstack((medical, csr_matrix(basis), csr_matrix(bmi_by_age), product), format="csr")


def make_features(
    frame: pd.DataFrame,
    feature_columns: list[str],
    common_codes: dict[str, pd.Index],
) -> pd.DataFrame:
    features = frame[feature_columns].copy()
    missing = features.isna()
    features["missing_total"] = missing.sum(axis=1)
    for prefix in ("Family_Hist_", "Medical_History_"):
        features[f"{prefix}missing_count"] = missing.loc[:, missing.columns.str.startswith(prefix)].sum(axis=1)

    keyword_columns = [col for col in feature_columns if col.startswith("Medical_Keyword_")]
    keyword_count = features[keyword_columns].sum(axis=1)
    bmi = features["BMI"]
    features["keyword_count"] = keyword_count
    features["bmi_x_keyword_count"] = bmi * keyword_count
    features["bmi_x_age"] = bmi * features["Ins_Age"]
    features["weight_over_height"] = features["Wt"] / features["Ht"].where(features["Ht"].ne(0))

    product = features[PRODUCT_CODE].astype("string")
    features[PRODUCT_CODE] = product.fillna("__missing__").astype(object)
    features[PRODUCT_PARTS[0]] = product.str[0].fillna("__missing__").astype(object)
    features[PRODUCT_PARTS[1]] = product.str[1:].fillna("__missing__").astype(object)
    for col in CODED_COLUMNS:
        codes = features[col].astype("Int64").astype("string").fillna("__missing__")
        if col in common_codes:
            codes = codes.where(codes.isin(common_codes[col]), "__other__")
        features[col] = codes.astype(object)
    return features


def fit_and_predict(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Fit on the training fold and return probabilities in Response order 1–8."""
    feature_columns = [col for col in train_df.columns if col not in ("Id", "Response")]
    common_codes = {}
    for col in CODED_COLUMNS:
        counts = train_df[col].astype("Int64").astype("string").fillna("__missing__").value_counts()
        if len(counts) > ONE_HOT_LIMIT:
            common_codes[col] = counts.index[: ONE_HOT_LIMIT - 1]

    history_columns = [
        col for col in feature_columns
        if col.startswith("Medical_History_") and col not in MEDICAL_NUMERIC
    ]
    keyword_columns = [col for col in feature_columns if col.startswith("Medical_Keyword_")]
    encoder = OneHotEncoder(handle_unknown="ignore").fit(train_df[history_columns])
    medical_train = medical_design(train_df, history_columns, keyword_columns, encoder)
    y_train = train_df["Response"].to_numpy(dtype=np.int64) - 1
    tail_targets = np.column_stack((y_train <= 1, y_train >= 6)).astype(np.float64)
    context_medians = train_df[CONTINUOUS_CONTEXT].median().fillna(0.0)
    knots = np.repeat(np.linspace(0.0, 1.0, 7)[:, None], len(CONTINUOUS_CONTEXT), axis=1)
    splines = SplineTransformer(knots=knots, degree=2, extrapolation="constant").fit(
        train_df[CONTINUOUS_CONTEXT].fillna(context_medians)
    )
    product_encoder = OneHotEncoder(handle_unknown="ignore").fit(train_df[[PRODUCT_CODE]])
    ordinal_train = ordinal_design(train_df, medical_train, splines, context_medians, product_encoder)
    nonlinear_train = nonlinear_medical_design(train_df, medical_train, keyword_columns)
    threads = int(os.environ.get("AUTORESEARCH_NUM_THREADS", "4"))
    nonlinear_model = LGBMRegressor(
        objective="regression",
        n_estimators=180,
        learning_rate=0.06,
        max_depth=4,
        num_leaves=12,
        min_child_samples=80,
        reg_lambda=10.0,
        n_jobs=threads,
        force_col_wise=True,
        verbosity=-1,
    )

    # Train the score models without the rows whose scores CatBoost will see.
    scores = np.empty_like(tail_targets)
    ordinal_scores = np.empty(len(train_df), dtype=np.float64)
    nonlinear_scores = np.empty(len(train_df), dtype=np.float64)
    for fit_rows, held_out in KFold(n_splits=5, shuffle=True, random_state=42).split(medical_train):
        ridge = Ridge(alpha=50.0, solver="lsqr").fit(medical_train[fit_rows], tail_targets[fit_rows])
        scores[held_out] = ridge.predict(medical_train[held_out])
        ordinal_ridge = Ridge(alpha=25.0, solver="lsqr").fit(ordinal_train[fit_rows], y_train[fit_rows])
        ordinal_scores[held_out] = ordinal_ridge.predict(ordinal_train[held_out])
        nonlinear_model.fit(nonlinear_train[fit_rows], y_train[fit_rows])
        nonlinear_scores[held_out] = nonlinear_model.booster_.predict(nonlinear_train[held_out], num_threads=threads)
    nonlinear_model.fit(nonlinear_train, y_train)
    inference_ridge = Ridge(alpha=50.0, solver="lsqr").fit(medical_train, tail_targets)
    inference_ordinal = Ridge(alpha=25.0, solver="lsqr").fit(ordinal_train, y_train)
    x_train = make_features(train_df, feature_columns, common_codes)
    x_train[list(MEDICAL_SCORES)] = scores
    x_train[ORDINAL_SCORE] = ordinal_scores
    x_train[NONLINEAR_MEDICAL_SCORE] = nonlinear_scores

    use_gpu = get_gpu_device_count() > 0
    full_iterations = 850 if use_gpu else 650
    # Small samples need fewer rounds to avoid fitting noise in rare categories.
    iterations = min(full_iterations, round(full_iterations * np.sqrt(len(train_df) / 8000)))
    model = CatBoostClassifier(
        loss_function="MultiClass",
        iterations=iterations,
        learning_rate=0.065 if use_gpu else 0.075,
        depth=6,
        l2_leaf_reg=6,
        border_count=64,
        one_hot_max_size=ONE_HOT_LIMIT,
        max_ctr_complexity=1,
        boosting_type="Plain",
        task_type="GPU" if use_gpu else "CPU",
        cat_features=[PRODUCT_CODE, *PRODUCT_PARTS, *CODED_COLUMNS],
        thread_count=threads,
        random_seed=42,
        allow_writing_files=False,
        verbose=False,
    )
    model.fit(x_train, y_train)

    def predict(frame: pd.DataFrame) -> np.ndarray:
        probabilities = np.zeros((len(frame), 8), dtype=np.float64)
        if len(frame):
            features = make_features(frame, feature_columns, common_codes)
            design = medical_design(frame, history_columns, keyword_columns, encoder)
            features[list(MEDICAL_SCORES)] = inference_ridge.predict(design)
            ordinal = ordinal_design(frame, design, splines, context_medians, product_encoder)
            features[ORDINAL_SCORE] = inference_ordinal.predict(ordinal)
            nonlinear = nonlinear_medical_design(frame, design, keyword_columns)
            features[NONLINEAR_MEDICAL_SCORE] = nonlinear_model.booster_.predict(nonlinear, num_threads=threads)
            probabilities[:, model.classes_] = model.predict_proba(features, thread_count=threads)
        return probabilities

    return predict(val_df), predict(test_df) if test_df is not None else None
