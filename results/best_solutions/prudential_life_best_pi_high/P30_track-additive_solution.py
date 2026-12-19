"""Penalized partial proportional-odds spline model for ordinal risk."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.optimize import minimize
from scipy.sparse import csr_matrix, hstack
from scipy.special import expit, logit
from sklearn.model_selection import KFold
from sklearn.preprocessing import OneHotEncoder, SplineTransformer
from threadpoolctl import threadpool_limits


BODY = ("BMI", "Wt", "Ht", "Ins_Age")
CONTINUOUS = BODY + (
    "Product_Info_4", "Employment_Info_1", "Employment_Info_4", "Employment_Info_6",
    "Insurance_History_5", "Family_Hist_2", "Family_Hist_3", "Family_Hist_4",
    "Family_Hist_5", "Medical_History_1", "Medical_History_10", "Medical_History_15",
    "Medical_History_24", "Medical_History_32",
)
POINT_MASSES = (
    "Product_Info_4", "Employment_Info_1", "Employment_Info_4", "Employment_Info_6",
    "Insurance_History_5", "Medical_History_1", "Medical_History_10", "Medical_History_15",
    "Medical_History_24", "Medical_History_32",
)
MEDICAL_NUMERIC = [f"Medical_History_{i}" for i in (1, 10, 15, 24, 32)]
KEYWORDS = [f"Medical_Keyword_{i}" for i in range(1, 49)]
KEYWORD_DRIVERS = [f"Medical_Keyword_{i}" for i in (3, 15, 23, 25, 42, 48)]
HISTORY_DRIVERS = [f"Medical_History_{i}" for i in (4, 6, 13, 16, 23, 29, 39)]


def fit_medical_score(train_df, response, threads):
    """Return out-of-fold scores and a scorer refitted on all training rows."""
    history_columns = [c for c in train_df if c.startswith("Medical_History_") and c not in MEDICAL_NUMERIC]

    def design(frame, encoder):
        keywords = frame[KEYWORDS].fillna(0).to_numpy(dtype=np.float32)
        numeric = frame[MEDICAL_NUMERIC].to_numpy(dtype=np.float32)
        observed = np.column_stack((~np.isnan(numeric), numeric, keywords.sum(axis=1)))
        return hstack((encoder.transform(frame[history_columns]), csr_matrix(keywords),
                       csr_matrix(observed)), format="csr")

    model = LGBMRegressor(
        objective="regression", n_estimators=180, learning_rate=0.06,
        max_depth=4, num_leaves=12, min_child_samples=80, reg_lambda=10.0,
        n_jobs=threads, force_col_wise=True, verbosity=-1,
    )

    def fit(frame, target):
        encoder = OneHotEncoder(handle_unknown="ignore", dtype=np.float32).fit(frame[history_columns])
        model.fit(design(frame, encoder), target)
        return encoder

    scores = np.empty(len(train_df), dtype=np.float64)
    for fit_rows, held_out in KFold(n_splits=5, shuffle=True, random_state=42).split(train_df):
        encoder = fit(train_df.iloc[fit_rows], response[fit_rows])
        scores[held_out] = model.booster_.predict(
            design(train_df.iloc[held_out], encoder), num_threads=threads,
        )
    center = scores.mean()
    scale = scores.std() or 1.0
    encoder = fit(train_df, response)

    def predict(frame):
        raw = model.booster_.predict(design(frame, encoder), num_threads=threads)
        return ((raw - center) / scale)[:, None]

    return ((scores - center) / scale)[:, None], predict


class SplineDesign:
    def __init__(self, train: pd.DataFrame):
        self.columns = [c for c in train if c not in ("Id", "Response")]
        self.missing = [c for c in self.columns if train[c].isna().any()]
        self.levels = {}
        for c in self.columns:
            if c in CONTINUOUS or c in KEYWORDS:
                continue
            counts = train[c].value_counts()
            if len(counts) == 2:
                counts = counts.iloc[1:]
            self.levels[c] = counts[counts >= 3].index.to_numpy()

        self.spikes = {}
        self.splines = {}
        self.coarse = {}
        for c in CONTINUOUS:
            observed = train[c].dropna().to_numpy(dtype=np.float64)
            if c in POINT_MASSES:
                counts = train[c].value_counts()
                self.spikes[c] = counts[counts >= max(12, 0.025 * len(observed))].index[:10].to_numpy()
            self.splines[c] = self._fit_spline(observed, 11 if c in BODY else 7)
            if c in BODY or c == "Product_Info_4":
                self.coarse[c] = self._fit_spline(observed, 4)

        keywords = train[KEYWORDS].fillna(0).to_numpy(dtype=np.float32)
        self.keyword_pairs = np.where(np.triu(keywords.T @ keywords >= max(18, 0.0015 * len(train)), k=1))
        self.medical_levels = {}
        for c in self.columns:
            if not c.startswith("Medical_History_"):
                continue
            counts = train[c].value_counts()
            if c not in CONTINUOUS:
                counts = counts.iloc[1:]
            else:
                counts = counts[counts.index.isin(self.spikes[c])]
            self.medical_levels[c] = counts[counts >= max(12, 0.002 * len(train))].index.to_numpy()
        self.medical_missing = [c for c in self.medical_levels if c in self.missing]
        self.patterns = {}
        for prefix in ("Family_", "Medical_", "Insurance_", "Employment_", ""):
            columns = [c for c in self.missing if c.startswith(prefix)]
            if len(columns) < 2:
                continue
            pattern = self._missing_pattern(train, columns)
            counts = pd.Series(pattern).value_counts()
            self.patterns[prefix] = (columns, counts[counts >= max(10, 0.001 * len(train))].index.to_numpy())

    @staticmethod
    def _fit_spline(values, n_knots):
        if np.unique(values).size < 2:
            return None
        knots = np.unique(np.quantile(values, np.linspace(0, 1, n_knots)))
        return SplineTransformer(degree=2, knots=knots[:, None], extrapolation="constant").fit(knots[:, None])

    @staticmethod
    def _evaluate_spline(spline, values):
        if spline is None:
            return np.empty((len(values), 0), dtype=np.float32)
        valid = np.isfinite(values)
        basis = np.zeros((len(values), spline.n_features_out_), dtype=np.float32)
        if valid.any():
            basis[valid] = spline.transform(values[valid, None])
        return basis

    @staticmethod
    def _missing_pattern(frame, columns):
        weights = np.left_shift(1, np.arange(len(columns)))
        return frame[columns].isna().to_numpy(dtype=np.int32) @ weights

    def medical_indicators(self, frame):
        history = [frame[c].to_numpy()[:, None] == levels
                   for c, levels in self.medical_levels.items()]
        return np.column_stack([*history, frame[self.medical_missing].isna(),
                                frame[KEYWORDS].fillna(0).to_numpy() != 0]).astype(np.float32)

    def transform(self, frame, medical_score):
        blocks = []
        penalties = []

        def add(values, shared=2.0, deviation=8.0):
            blocks.append(np.asarray(values, dtype=np.float32))
            penalties.extend([(shared, deviation)] * values.shape[1])

        def interact(left, right, shared=5.0, deviation=22.0):
            add((left[:, :, None] * right[:, None, :]).reshape(len(frame), left.shape[1] * right.shape[1]),
                shared, deviation)

        for c, levels in self.levels.items():
            add(frame[c].to_numpy()[:, None] == levels)

        product = frame["Product_Info_2"].fillna("").astype(str).to_numpy()
        product_group = np.column_stack([pd.Series(product).str.startswith(letter) for letter in "ABCDE"])
        product_level = product[:, None] == self.levels["Product_Info_2"]
        add(product_group)
        add(np.column_stack([pd.Series(product).str.endswith(str(i)) for i in range(1, 9)]))

        for c, spline in self.splines.items():
            raw = frame[c].to_numpy(dtype=np.float64)
            add(self._evaluate_spline(spline, raw), shared=1.5, deviation=6.0)
            if c in self.spikes:
                add(raw[:, None] == self.spikes[c])
        coarse = {c: self._evaluate_spline(spline, frame[c].to_numpy(dtype=np.float64))
                  for c, spline in self.coarse.items()}

        missing = frame[self.missing].isna().to_numpy()
        add(missing)
        for columns, levels in self.patterns.values():
            add(self._missing_pattern(frame, columns)[:, None] == levels, shared=4.0, deviation=14.0)
        add(missing.sum(axis=1)[:, None] == np.arange(len(self.missing) + 1))

        keywords = frame[KEYWORDS].fillna(0).to_numpy(dtype=np.float32)
        keyword_count = keywords.sum(axis=1)
        burden = np.column_stack([keyword_count == 0, keyword_count == 1, keyword_count == 2,
                                  (keyword_count >= 3) & (keyword_count <= 4), keyword_count >= 5])
        add(keywords)
        add(burden)
        # Split the pooled tail with overlapping steps so neighboring counts share effects.
        add(keyword_count[:, None] >= np.array([4, 6, 7, 8]), shared=8.0, deviation=32.0)
        left, right = self.keyword_pairs
        add(keywords[:, left] * keywords[:, right], shared=6.0, deviation=25.0)

        # A flag's context excludes the flag itself. Use a separate change for the
        # first co-occurrence and a bounded slope for additional findings.
        other_keywords = np.maximum(keyword_count[:, None] - keywords, 0)
        add(keywords * (other_keywords >= 1), shared=12.0, deviation=48.0)
        additional_burden = np.log1p(np.clip(other_keywords - 1, 0, 5)) / np.log(6.0)
        add(keywords * additional_burden, shared=12.0, deviation=48.0)

        bmi, weight, height, age = (coarse[c] for c in BODY)
        amount = coarse["Product_Info_4"]
        for left_basis, right_basis in ((bmi, age), (bmi, height), (weight, age), (bmi, burden),
                                        (age, burden), (bmi, amount), (age, amount)):
            interact(left_basis, right_basis)
        interact(product_level, amount)
        interact(product_group, bmi)
        interact(product_group, age)
        interact(product_group, burden)
        drivers = np.column_stack([frame[c].to_numpy() == 1 for c in KEYWORD_DRIVERS + HISTORY_DRIVERS])
        interact(drivers, bmi)
        interact(drivers, age)
        interact(drivers, burden)
        interact(drivers, amount)
        add(medical_score, shared=2.0, deviation=1024.0)
        return np.concatenate(blocks, axis=1), np.asarray(penalties)


def fit_ordinal(design, response, penalties, warm_start=None):
    """Fit cumulative logits with a ridge penalty on shared and threshold-specific effects."""
    n, width = design.shape
    targets = (response[:, None] > np.arange(1, 8)).astype(np.float32)
    initial_intercepts = logit((targets.sum(axis=0) + 0.5) / (n + 1))
    shared_ridge, deviation_ridge = penalties.T[:, :, None] / n
    # Scale optimization coordinates by a diagonal approximation to curvature.
    scale = 1 / np.sqrt(np.einsum("ij,ij->j", design, design) / n + 4 * deviation_ridge[:, 0])

    def objective(parameters):
        coefficients = parameters[:-7].reshape(width, 7) * scale[:, None]
        intercepts = parameters[-7:]
        logits = design @ coefficients.astype(np.float32)
        logits += intercepts.astype(np.float32)
        losses = np.logaddexp(0, np.where(targets, -logits, logits))
        residual = expit(logits) - targets

        # Discourage crossed cumulative logits while allowing different threshold slopes.
        violation = np.maximum(logits[:, 1:] - logits[:, :-1], 0)
        residual[:, 1:] += 0.2 * violation
        residual[:, :-1] -= 0.2 * violation
        loss = (losses.sum(dtype=np.float64) + 0.1 * np.square(violation).sum(dtype=np.float64)) / n

        shared = coefficients.mean(axis=1, keepdims=True)
        deviations = coefficients - shared
        loss += 0.5 * np.sum(7 * shared_ridge * shared**2 + deviation_ridge * np.square(deviations).sum(axis=1, keepdims=True))
        ridge_gradient = shared_ridge * shared + deviation_ridge * deviations
        slope_gradient = ((design.T @ residual) / n + ridge_gradient) * scale[:, None]
        return loss, np.concatenate((slope_gradient.ravel(), residual.mean(axis=0, dtype=np.float64)))

    initial_slopes = np.zeros((width, 7))
    maxiter = 190
    if warm_start is not None:
        slopes, initial_intercepts = warm_start
        initial_slopes[:len(slopes)] = slopes / scale[:len(slopes), None]
        maxiter = 75
    initial = np.concatenate((initial_slopes.ravel(), initial_intercepts))
    fit = minimize(objective, initial, method="L-BFGS-B", jac=True,
                   options={"maxiter": maxiter, "ftol": 2e-8, "gtol": 3e-5, "maxcor": 12})
    coefficients = fit.x[:-7].reshape(width, 7) * scale[:, None]
    return coefficients.astype(np.float32), fit.x[-7:].astype(np.float32)


def ordered_probabilities(probabilities):
    """Project each row onto decreasing sequences by isotonic least squares."""
    cumulative = np.pad(np.cumsum(probabilities, axis=1, dtype=np.float64), ((0, 0), (1, 0)))
    ordered = np.empty_like(probabilities)
    for k in range(7):
        ends = np.arange(k + 1, 8)
        starts = np.arange(k + 1)
        means = (cumulative[:, None, ends] - cumulative[:, starts, None]) / (ends - starts[:, None])
        ordered[:, k] = means.max(axis=2).min(axis=1)
    return ordered


def select_medical_pairs(indicators, response, probabilities):
    """Screen supported history interactions using the base model's training residuals."""
    history_size = indicators.shape[1] - len(KEYWORDS)
    history = indicators[:, :history_size]
    counts = history.T @ indicators
    marginal_counts = indicators.sum(axis=0)
    rows, cols = np.indices(counts.shape)
    supported = (rows < cols) & (counts >= max(20, 0.0015 * len(response)))
    # Require support for each main effect outside the joint cell as well.
    supported &= counts + 15 <= np.minimum(marginal_counts[:history_size, None], marginal_counts)
    mean = 1 + probabilities.sum(axis=1)
    variance = 1 + probabilities @ np.arange(3, 16, 2, dtype=np.float32) - mean**2
    residual = (response - mean).astype(np.float32)
    signal = (history * residual[:, None]).T @ indicators
    noise = (history * np.maximum(variance, 0)[:, None]).T @ indicators
    scores = np.abs(signal) / np.sqrt(noise + 30)
    rows, cols = np.where(supported & (scores >= 2.5))
    order = np.argsort(-scores[rows, cols], kind="stable")
    pairs = []
    masks = []
    for i, j in zip(rows[order], cols[order]):
        active = (indicators[:, i] * indicators[:, j]).astype(bool)
        if any(np.count_nonzero(active & other) > 0.85 * np.count_nonzero(active | other)
               for other in masks):
            continue
        pairs.append((i, j))
        masks.append(active)
        if len(pairs) == 64:
            break
    return np.asarray(pairs, dtype=np.intp).reshape(-1, 2).T


def fit_and_predict(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Return seven exceedance probabilities in input row order."""
    threads = int(os.environ.get("AUTORESEARCH_NUM_THREADS", "4"))
    with threadpool_limits(limits=threads, user_api="blas"):
        response = train_df["Response"].to_numpy()
        medical_score, predict_medical_score = fit_medical_score(train_df, response, threads)
        features = SplineDesign(train_df)
        train, penalties = features.transform(train_df, medical_score)
        slopes, intercepts = fit_ordinal(train, response, penalties)
        medical = features.medical_indicators(train_df)
        probabilities = ordered_probabilities(expit(train @ slopes + intercepts))
        left, right = select_medical_pairs(medical, response, probabilities)
        if len(left):
            train = np.column_stack((train, medical[:, left] * medical[:, right]))
            penalties = np.vstack((penalties, np.tile([8.0, 32.0], (len(left), 1))))
            slopes, intercepts = fit_ordinal(train, response, penalties, (slopes, intercepts))
        del train, medical

        def predict(frame):
            if frame.empty:
                return np.empty((0, 7), dtype=np.float32)
            design, _ = features.transform(frame, predict_medical_score(frame))
            width = design.shape[1]
            logits = design @ slopes[:width] + intercepts
            if len(left):
                indicators = features.medical_indicators(frame)
                logits += (indicators[:, left] * indicators[:, right]) @ slopes[width:]
            return ordered_probabilities(expit(logits))

        return predict(val_df), predict(test_df) if test_df is not None else None
