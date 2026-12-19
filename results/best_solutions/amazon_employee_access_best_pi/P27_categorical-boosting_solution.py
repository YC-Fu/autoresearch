"""CatBoost approval probabilities with fold-local categorical support features."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.sparse import csr_matrix


FEATURE_COLUMNS = [
    "RESOURCE",
    "MGR_ID",
    "ROLE_ROLLUP_1",
    "ROLE_ROLLUP_2",
    "ROLE_DEPTNAME",
    "ROLE_FAMILY_DESC",
    "ROLE_FAMILY",
    "ROLE_CODE",
]

INTERACTIONS = [
    ("RESOURCE", "MGR_ID"),
    ("RESOURCE", "ROLE_ROLLUP_1"),
    ("RESOURCE", "ROLE_ROLLUP_2"),
    ("RESOURCE", "ROLE_DEPTNAME"),
    ("RESOURCE", "ROLE_FAMILY"),
    ("RESOURCE", "ROLE_FAMILY_DESC"),
    ("RESOURCE", "ROLE_CODE"),
    ("MGR_ID", "ROLE_DEPTNAME"),
    ("MGR_ID", "ROLE_CODE"),
    ("MGR_ID", "ROLE_FAMILY_DESC"),
    ("ROLE_DEPTNAME", "ROLE_CODE"),
    ("RESOURCE", "MANAGER_ROLE_PROFILE"),
]

PROFILE_COLUMNS = ("MGR_ID", "ROLE_ROLLUP_2", "ROLE_DEPTNAME", "ROLE_CODE", "ROLE_FAMILY_DESC")
DIVERSITY_PAIRS = (
    ("RESOURCE", "MGR_ID"),
    ("RESOURCE", "ROLE_DEPTNAME"),
    ("RESOURCE", "ROLE_CODE"),
    ("MGR_ID", "RESOURCE"),
)
AUDIENCE_COLUMNS = ("MGR_ID", "ROLE_DEPTNAME", "ROLE_FAMILY_DESC", "MANAGER_ROLE_PROFILE")
CONCENTRATION_COLUMNS = ("MGR_ID", "ROLE_ROLLUP_2", "ROLE_DEPTNAME", "ROLE_FAMILY")


def categorical_keys(frame: pd.DataFrame) -> pd.DataFrame:
    keys = frame[FEATURE_COLUMNS].astype(str)
    profile = keys[PROFILE_COLUMNS[0]]
    for column in PROFILE_COLUMNS[1:]:
        profile = profile + ":" + keys[column]
    keys["MANAGER_ROLE_PROFILE"] = profile
    for left, right in INTERACTIONS:
        keys[f"{left}__{right}"] = keys[left] + ":" + keys[right]
    return keys


class AudienceOverlap:
    """Count degree-weighted alternate paths between a resource and a context."""

    def __init__(self, resource_ids: np.ndarray, contexts: pd.Series):
        context_ids, self.context_index = pd.factorize(contexts)
        self.incidence = csr_matrix(
            (np.ones(len(resource_ids)), (resource_ids, context_ids)),
            shape=(int(resource_ids.max()) + 1, len(self.context_index)),
        )
        self.incidence.data.fill(1.0)
        self.resource_weight = 1.0 / np.sqrt(self.incidence.getnnz(axis=1))
        context_weight = 1.0 / np.sqrt(self.incidence.getnnz(axis=0))
        self.weighted_audience = self.incidence.multiply(context_weight).tocsr()
        self.audience_weight = np.asarray(self.weighted_audience.sum(axis=1)).ravel()
        self.context_weight = context_weight

        weighted_resources = self.incidence.multiply(self.resource_weight[:, None]).tocsr()
        self.context_resource_weight = np.asarray(weighted_resources.sum(axis=0)).ravel()
        self.shared_resources = (self.incidence.T @ weighted_resources).tocsr()
        self.shared_resources.setdiag(0)
        self.shared_resources.eliminate_zeros()

    def score(self, resource_ids: np.ndarray, contexts: pd.Series) -> dict[str, np.ndarray]:
        context_ids = self.context_index.get_indexer(contexts)
        scores = {
            name: np.zeros(len(resource_ids), dtype=np.float32)
            for name in ("overlap", "path_density", "audience_coverage")
        }
        known = np.flatnonzero((resource_ids >= 0) & (context_ids >= 0))
        for offset in range(0, len(known), 2048):
            rows = known[offset:offset + 2048]
            resources = resource_ids[rows]
            audience = context_ids[rows]
            paths = self.weighted_audience[resources].multiply(self.shared_resources[audience])
            # Remove paths that return through the query resource. The projection's
            # zero diagonal already excludes the query context as an intermediate.
            direct = np.asarray(self.incidence[resources, audience]).ravel()
            query_resource_weight = self.resource_weight[resources] * direct
            other_audience_weight = self.audience_weight[resources] - self.context_weight[audience] * direct
            other_resource_weight = self.context_resource_weight[audience] - query_resource_weight
            totals = np.asarray(paths.sum(axis=1)).ravel()
            alternate = totals - query_resource_weight * other_audience_weight
            alternate = np.where(alternate > 1e-10, alternate, 0.0)
            scores["overlap"][rows] = alternate

            # The denominator counts weighted pairs of possible intermediates.
            possible = other_audience_weight * other_resource_weight
            scores["path_density"][rows] = np.divide(
                alternate, possible, out=np.zeros_like(alternate), where=possible > 1e-10,
            )

            # Mark each intermediate context that has at least one alternate path.
            return_weights = np.repeat(query_resource_weight, np.diff(paths.indptr))
            context_weights = self.context_weight[paths.indices]
            has_alternate = paths.data - return_weights * context_weights > 1e-10
            paths.data = context_weights * has_alternate
            covered = np.asarray(paths.sum(axis=1)).ravel()
            scores["audience_coverage"][rows] = np.divide(
                covered, other_audience_weight, out=np.zeros_like(covered), where=other_audience_weight > 1e-10,
            )

        return scores


def fit_and_predict(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Fit on this fold and return approval probabilities in input row order."""
    train_keys = categorical_keys(train_df)
    train_resource_ids, resource_index = pd.factorize(train_keys["RESOURCE"])
    overlap = {
        column: AudienceOverlap(train_resource_ids, train_keys[column])
        for column in AUDIENCE_COLUMNS
    }
    counts = {column: train_keys[column].value_counts() for column in train_keys}
    distinct_counts = {
        (anchor, neighbor): train_keys.groupby(anchor, sort=False)[neighbor].nunique()
        for anchor, neighbor in DIVERSITY_PAIRS
    }

    matching_audience_pairs = {}
    for column in CONCENTRATION_COLUMNS:
        group_sizes = train_keys.groupby(["RESOURCE", column], sort=False).size()
        matching_audience_pairs[column] = (group_sizes * (group_sizes - 1)).groupby(level=0).sum()

    def with_support(keys: pd.DataFrame, own_row: int = 0) -> pd.DataFrame:
        # Measure how many other training requests support each key.
        support = {
            f"{column}__count": keys[column].map(count).fillna(0).astype(np.float32) - own_row
            for column, count in counts.items()
        }
        for left, right in INTERACTIONS:
            joint = f"{left}__{right}"
            joint_support = support[f"{joint}__count"]
            support[f"{joint}__share_of_left"] = joint_support / support[f"{left}__count"].clip(lower=1)
            if left == "RESOURCE":
                support[f"{joint}__share_of_right"] = joint_support / support[f"{right}__count"].clip(lower=1)

        for (anchor, neighbor), count in distinct_counts.items():
            # Removing this row removes a neighbor only if no other row has the pair.
            joint = "RESOURCE__MGR_ID" if neighbor == "RESOURCE" else f"{anchor}__{neighbor}"
            distinct = keys[anchor].map(count).fillna(0).astype(np.float32)
            support[f"{anchor}__distinct_{neighbor}"] = distinct - own_row * (support[f"{joint}__count"] == 0)
        resource_count = support["RESOURCE__count"].to_numpy()
        audience_pairs = resource_count * (resource_count - 1)
        for column, counts_by_resource in matching_audience_pairs.items():
            joint = f"RESOURCE__{column}"
            # Each matching request paired with the current row contributes twice.
            matching = keys["RESOURCE"].map(counts_by_resource).fillna(0).to_numpy(dtype=np.float32)
            matching -= 2 * own_row * support[f"{joint}__count"].to_numpy()
            support[f"{joint}__audience_concentration"] = np.divide(
                matching, audience_pairs, out=np.zeros_like(matching), where=audience_pairs > 0,
            )
        resource_ids = resource_index.get_indexer(keys["RESOURCE"])
        for column, graph in overlap.items():
            for score, values in graph.score(resource_ids, keys[column]).items():
                support[f"RESOURCE__{column}__audience_{score}"] = values
        return pd.concat([keys, pd.DataFrame(support, index=keys.index)], axis=1)

    y_train = train_df["ACTION"].to_numpy()
    model = CatBoostClassifier(
        loss_function="Logloss",
        task_type="CPU",
        iterations=700,
        depth=5,
        learning_rate=0.07,
        l2_leaf_reg=5,
        boosting_type="Plain",
        max_ctr_complexity=1,
        simple_ctr=[f"Borders:Prior={y_train.mean():.8f}:Prior=0.5"],
        cat_features=train_keys.columns.tolist(),
        thread_count=int(os.environ.get("AUTORESEARCH_NUM_THREADS", "4")),
        random_seed=42,
        allow_writing_files=False,
        verbose=False,
    )
    regularized_params = model.get_params()
    regularized_params.update(depth=4, l2_leaf_reg=8, random_seed=137)
    regularized_model = CatBoostClassifier(**regularized_params)
    train_features = with_support(train_keys, own_row=1)
    model.fit(train_features, y_train)
    regularized_model.fit(train_features, y_train)

    def predict(frame: pd.DataFrame) -> np.ndarray:
        if frame.empty:
            return np.empty(0, dtype=np.float64)
        features = with_support(categorical_keys(frame))
        return 0.65 * model.predict_proba(features)[:, 1] + 0.35 * regularized_model.predict_proba(features)[:, 1]

    return predict(val_df), predict(test_df) if test_df is not None else None
