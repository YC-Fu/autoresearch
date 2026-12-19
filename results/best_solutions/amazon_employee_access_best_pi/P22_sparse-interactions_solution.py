"""Sparse logistic regression and smoothed conditional access likelihoods."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits


TARGET = "ACTION"
# Scaling a one-hot column by s divides the L2 penalty on its logit effect by s**2.
MAIN_EFFECTS = (
    (("RESOURCE",), 1.4),
    (("MGR_ID",), 1.0),
    (("ROLE_ROLLUP_1",), 0.9),
    (("ROLE_ROLLUP_2",), 0.9),
    (("ROLE_DEPTNAME",), 1.0),
    (("ROLE_TITLE",), 1.15),
    (("ROLE_FAMILY_DESC",), 0.9),
    (("ROLE_FAMILY",), 0.9),
)
RESOURCE_INTERACTIONS = (
    (("RESOURCE", "ROLE_ROLLUP_1"), 1.3),
    (("RESOURCE", "ROLE_ROLLUP_2"), 1.3),
    (("RESOURCE", "ROLE_FAMILY"), 1.3),
    (("RESOURCE", "ROLE_DEPTNAME"), 1.2),
    (("RESOURCE", "ROLE_TITLE"), 1.05),
    (("RESOURCE", "MGR_ID"), 0.85),
    (("RESOURCE", "ROLE_FAMILY_DESC"), 0.85),
    (("RESOURCE", "ROLE_DEPTNAME", "ROLE_TITLE"), 0.70),
)
ORGANIZATION_INTERACTIONS = (
    (("MGR_ID", "ROLE_ROLLUP_2"), 0.50),
    (("MGR_ID", "ROLE_DEPTNAME"), 0.65),
    (("MGR_ID", "ROLE_TITLE"), 0.65),
    (("MGR_ID", "ROLE_FAMILY_DESC"), 0.50),
    (("ROLE_DEPTNAME", "ROLE_TITLE"), 0.65),
    (("ROLE_ROLLUP_2", "ROLE_DEPTNAME"), 0.50),
)


ROLE_PROFILE = tuple(columns[0] for columns, _ in MAIN_EFFECTS[2:])
PROFILE_CONTEXTS = (ROLE_PROFILE, ("RESOURCE",) + ROLE_PROFILE, ("MGR_ID",) + ROLE_PROFILE)
LIKELIHOOD_EDGES = tuple(
    (columns, (columns[0],), (columns[1],))
    for columns, _ in RESOURCE_INTERACTIONS + ORGANIZATION_INTERACTIONS
    if len(columns) == 2
) + tuple((columns, (columns[0],), ROLE_PROFILE) for columns in PROFILE_CONTEXTS[1:])
LIKELIHOOD_NODES = tuple(columns for columns, _ in MAIN_EFFECTS) + (ROLE_PROFILE,)


def _keys(frame: pd.DataFrame, columns: tuple[str, ...]) -> pd.Index:
    if len(columns) == 1:
        return pd.Index(frame[columns[0]])
    return pd.MultiIndex.from_frame(frame[list(columns)])


def _likelihood_features(
    reference: dict[tuple[str, ...], np.ndarray],
    query: dict[tuple[str, ...], np.ndarray],
    widths: dict[tuple[str, ...], int],
    labels: np.ndarray,
) -> np.ndarray:
    """Compute conditional log likelihood ratios from a labeled reference split."""
    class_sizes = np.bincount(labels, minlength=2)
    denials = labels == 0
    support = {}
    class_support = {}
    marginals = {}
    pooled_marginals = {}
    features = []
    for columns, codes in reference.items():
        # The last bin is reserved for unseen query codes (-1).
        width = widths[columns] + 1
        total = np.bincount(codes, minlength=width)
        denied = np.bincount(codes[denials], minlength=width)
        query_codes = query[columns]
        support[columns] = total[query_codes]
        class_support[columns] = np.column_stack((denied, total - denied))[query_codes]
        if columns in LIKELIHOOD_NODES:
            # Levels absent from this reference split share a single unseen outcome.
            outcomes = np.count_nonzero(total) + 1
            pooled = (support[columns] + 0.5) / (len(labels) + 0.5 * outcomes)
            probability = (class_support[columns] + 24.0 * pooled[:, None]) / (class_sizes + 24.0)
            pooled_marginals[columns] = pooled
            marginals[columns] = probability

    for columns in LIKELIHOOD_NODES:
        probability = marginals[columns]
        features.append(np.log(probability[:, 1] / probability[:, 0]))

    for joint, parent, child in LIKELIHOOD_EDGES:
        parent_support = support[parent]
        pooled_child = pooled_marginals[child]
        shared = (support[joint] + 12.0 * pooled_child) / (parent_support + 12.0)
        # In well-observed contexts the prior uses the shared conditional distribution.
        # With rare parents the class-specific child marginal supplies more of the prior.
        sharing = (parent_support / (parent_support + 20.0))[:, None]
        marginal = marginals[child]
        prior = sharing * shared[:, None] + (1.0 - sharing) * marginal
        conditional = (class_support[joint] + 10.0 * prior) / (class_support[parent] + 10.0)
        marginal_ratio = np.log(marginal[:, 1] / marginal[:, 0])
        conditional_ratio = np.log(conditional[:, 1] / conditional[:, 0])
        features.append(conditional_ratio - marginal_ratio)
    return np.column_stack(features)


def fit_and_predict(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Fit fold-local vocabularies and return approval probabilities."""
    blocks = {}
    for columns, scale in MAIN_EFFECTS + RESOURCE_INTERACTIONS + ORGANIZATION_INTERACTIONS:
        codes, vocabulary = pd.factorize(_keys(train_df, columns))
        counts = np.bincount(codes, minlength=len(vocabulary))
        peers = counts - 1.0
        if len(columns) == 1:
            weights = scale * np.sqrt((peers + 1.0) / (peers + 3.0))
        else:
            weights = scale * np.sqrt(peers / (peers + 3.0))
        # Singleton interactions still supply frequency statistics but have no coefficient.
        active = weights > 0
        feature_indices = np.cumsum(active) - 1
        blocks[columns] = (vocabulary, codes, counts, weights, feature_indices, int(active.sum()))

    distinct_counts = {}
    for columns, block in blocks.items():
        if len(columns) != 2:
            continue
        vocabulary = block[0]
        for level, column in enumerate(columns):
            marginal_vocabulary = blocks[(column,)][0]
            indices = marginal_vocabulary.get_indexer(vocabulary.get_level_values(level))
            distinct_counts[columns, column] = np.bincount(indices, minlength=len(marginal_vocabulary))

    profile_blocks = []
    for columns in PROFILE_CONTEXTS:
        codes, vocabulary = pd.factorize(_keys(train_df, columns))
        profile_blocks.append((columns, vocabulary, codes, np.bincount(codes)))

    likelihood_columns = set(LIKELIHOOD_NODES) | {joint for joint, _, _ in LIKELIHOOD_EDGES}
    tables = {columns: (block[0], block[1]) for columns, block in blocks.items()
              if columns in likelihood_columns}
    tables.update({columns: (vocabulary, codes) for columns, vocabulary, codes, _ in profile_blocks})
    train_codes = {columns: codes for columns, (_, codes) in tables.items()}
    widths = {columns: len(vocabulary) for columns, (vocabulary, _) in tables.items()}

    def encode(
        frame: pd.DataFrame, *, training: bool = False,
    ) -> tuple[sparse.csr_matrix, np.ndarray, dict[tuple[str, ...], np.ndarray]]:
        categorical = []
        log_support = {}
        marginal_codes = {}
        likelihood_codes = {}
        frequency_features = []
        for columns, (vocabulary, train_codes, counts, weights, feature_indices, width) in blocks.items():
            codes = train_codes if training else vocabulary.get_indexer(_keys(frame, columns))
            if columns in likelihood_columns:
                likelihood_codes[columns] = codes
            if len(columns) == 1:
                marginal_codes[columns[0]] = codes
            rows = np.flatnonzero(codes >= 0)
            known = codes[rows]
            coefficients = weights[known]
            active = coefficients > 0
            categorical.append(sparse.csr_matrix(
                (coefficients[active], (rows[active], feature_indices[known[active]])),
                shape=(len(frame), width),
            ))
            support = np.zeros(len(frame))
            support[rows] = counts[known] - int(training)
            log_count = np.log1p(support)
            log_support[columns] = log_count
            frequency_features.extend((0.4 * log_count, support > 0, support > 1))

            # Novelty carries different evidence when each side has many peers.
            # Take the support of the limiting side so unseen IDs back off to zero.
            if len(columns) > 1:
                marginal = np.minimum.reduce([log_support[(column,)] for column in columns])
                gap = marginal - log_count
                frequency_features.extend((0.4 * gap * (support == 0), 0.4 * gap * (support > 0)))

            if len(columns) == 2:
                unpaired = support == 0
                for column in columns:
                    endpoint_codes = marginal_codes[column]
                    seen = endpoint_codes >= 0
                    distinct = np.zeros(len(frame))
                    distinct[seen] = distinct_counts[columns, column][endpoint_codes[seen]]
                    if training:
                        # Removing a row removes its neighbor only for singleton pairs.
                        distinct -= unpaired
                    endpoint_support = log_support[(column,)]
                    log_distinct = np.log1p(distinct)
                    directional_gap = endpoint_support - log_count
                    frequency_features.extend((
                        0.4 * directional_gap * unpaired,
                        0.4 * directional_gap * ~unpaired,
                        0.4 * log_distinct,
                        0.4 * log_distinct * unpaired,
                    ))

        for columns, vocabulary, train_codes, counts in profile_blocks:
            codes = train_codes if training else vocabulary.get_indexer(_keys(frame, columns))
            likelihood_codes[columns] = codes
            seen = codes >= 0
            support = np.zeros(len(frame))
            support[seen] = counts[codes[seen]] - int(training)
            log_count = np.log1p(support)
            log_support[columns] = log_count
            frequency_features.extend((0.4 * log_count, support > 0, support > 1))
            if columns != ROLE_PROFILE:
                profile_gap = log_support[ROLE_PROFILE] - log_count
                frequency_features.extend((
                    0.4 * profile_gap * (support == 0),
                    0.4 * profile_gap * (support > 0),
                ))

        frequencies = np.column_stack(frequency_features)
        categorical.append(sparse.csr_matrix(frequencies))
        return sparse.hstack(categorical, format="csr"), frequencies, likelihood_codes

    x_train, frequencies, _ = encode(train_df, training=True)
    y_train = train_df[TARGET].to_numpy(dtype=np.int64)
    model = LogisticRegression(C=1.5, max_iter=1000, solver="lbfgs", tol=1e-5)
    threads = int(os.environ.get("AUTORESEARCH_NUM_THREADS", "4"))
    with threadpool_limits(limits=threads, user_api="blas"):
        model.fit(x_train, y_train)

    # Fit the likelihood calibrator on scores generated without the row's label.
    calibrator = None
    inner_folds = min(5, int(np.bincount(y_train, minlength=2).min()))
    if inner_folds >= 2:
        likelihood = np.empty((len(train_df), len(LIKELIHOOD_NODES) + len(LIKELIHOOD_EDGES)))
        splitter = StratifiedKFold(n_splits=inner_folds, shuffle=True, random_state=15)
        for reference, held_out in splitter.split(y_train, y_train):
            likelihood[held_out] = _likelihood_features(
                {columns: codes[reference] for columns, codes in train_codes.items()},
                {columns: codes[held_out] for columns, codes in train_codes.items()},
                widths,
                y_train[reference],
            )
        calibrator = HistGradientBoostingClassifier(
            max_iter=240, learning_rate=0.085, max_leaf_nodes=15, min_samples_leaf=35,
            l2_regularization=3.0, early_stopping=False,
        )
        with threadpool_limits(limits=threads):
            calibrator.fit(np.column_stack((likelihood, frequencies)), y_train)

    def predict(frame: pd.DataFrame) -> np.ndarray:
        if frame.empty:
            return np.empty(0, dtype=np.float64)
        sparse_features, frequencies, query_codes = encode(frame)
        log_odds = model.decision_function(sparse_features)
        if calibrator is not None:
            likelihood = _likelihood_features(train_codes, query_codes, widths, y_train)
            with threadpool_limits(limits=threads):
                conditional_odds = calibrator.decision_function(np.column_stack((likelihood, frequencies)))
            log_odds = 0.35 * log_odds + 0.65 * conditional_odds
        return expit(log_odds)

    return predict(val_df), predict(test_df) if test_df is not None else None
