"""CatBoost approval probabilities with fold-local categorical support features."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.sparse import csr_matrix
from scipy.special import logit
from sklearn.model_selection import StratifiedKFold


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
PEER_ANCHORS = ("RESOURCE", "MGR_ID")
ROLE_AGREEMENT = (
    ("ROLE_ROLLUP_2", 1),
    ("ROLE_DEPTNAME", 3),
    ("ROLE_CODE", 2),
    ("ROLE_FAMILY_DESC", 3),
    ("ROLE_FAMILY", 1),
)
ROLE_PRIOR_COLUMNS = ("ROLE_DEPTNAME", "ROLE_CODE", "ROLE_FAMILY_DESC", "ROLE_FAMILY")
PEER_FEATURE_NAMES = tuple(
    f"{anchor}__peer_{score}"
    for anchor in PEER_ANCHORS
    for score in ("approval_deviation", "log_weighted_support")
)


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


class PeerApproval:
    """Role-weighted approval votes on a reference resource-manager graph."""

    def __init__(self, reference: pd.DataFrame, targets: np.ndarray):
        role_columns, self.role_weights = zip(*ROLE_AGREEMENT)
        self.role_columns = list(role_columns)
        self.roles = reference[self.role_columns].to_numpy()
        self.approved = targets.astype(bool)
        self.prior = (targets.sum() + 0.5) / (len(targets) + 1)
        self.groups = {anchor: reference.groupby(anchor, sort=False).indices for anchor in PEER_ANCHORS}
        self.marginal_rates = {}
        for column in (*PEER_ANCHORS, *ROLE_PRIOR_COLUMNS):
            stats = pd.Series(targets).groupby(reference[column].to_numpy(), sort=False).agg(["size", "sum"])
            self.marginal_rates[column] = (stats["sum"] + 8 * self.prior) / (stats["size"] + 8)

        resources, resource_index = pd.factorize(reference["RESOURCE"])
        managers, manager_index = pd.factorize(reference["MGR_ID"])
        self.nodes = {"RESOURCE": resource_index, "MGR_ID": manager_index}
        self.node_ids = {"RESOURCE": resources, "MGR_ID": managers}
        incidence = csr_matrix(
            (np.ones(len(reference)), (resources, managers)),
            shape=(len(resource_index), len(manager_index)),
        )
        incidence.data.fill(1.0)
        self.projections = {}
        for anchor, edges in zip(PEER_ANCHORS, (incidence.T.tocsr(), incidence)):
            anchor_weight = 1.0 / np.sqrt(edges.getnnz(axis=0))
            weighted_edges = edges.multiply(anchor_weight).tocsr()
            degree_mass = np.asarray(weighted_edges.sum(axis=1)).ravel()
            self.projections[anchor] = (anchor_weight, weighted_edges @ edges.T, degree_mass)

    def score(self, query: pd.DataFrame) -> np.ndarray:
        rates = {
            column: query[column].map(values).fillna(self.prior).to_numpy()
            for column, values in self.marginal_rates.items()
        }
        role_prior = np.mean([rates[column] for column in ROLE_PRIOR_COLUMNS], axis=0)
        query_roles = query[self.role_columns].to_numpy()
        scores = np.zeros((len(query), len(PEER_FEATURE_NAMES)), dtype=np.float32)
        for direction, (anchor, opposite) in enumerate(zip(PEER_ANCHORS, reversed(PEER_ANCHORS))):
            backoff = (rates[anchor] + role_prior) / 2
            anchor_weight, shared_mass, degree_mass = self.projections[anchor]
            query_opposite = self.nodes[opposite].get_indexer(query[opposite])
            reference_groups = self.groups[anchor]
            for key, query_rows in query.groupby(anchor, sort=False).indices.items():
                reference_rows = reference_groups.get(key)
                if reference_rows is None:
                    continue
                query_rows = query_rows[query_opposite[query_rows] >= 0]
                if not len(query_rows):
                    continue

                other = self.node_ids[opposite][reference_rows]
                peers, peer_index, peer_counts = np.unique(other, return_inverse=True, return_counts=True)
                focal_weight = anchor_weight[self.nodes[anchor].get_loc(key)]
                peer_norm = np.sqrt((1 + np.maximum(degree_mass[peers] - focal_weight, 0)) * peer_counts)
                roles = self.roles[reference_rows]
                approved = self.approved[reference_rows]
                batch_size = max(1, 262_144 // len(reference_rows))
                for start in range(0, len(query_rows), batch_size):
                    rows = query_rows[start:start + batch_size]
                    query_nodes = query_opposite[rows]
                    unique_nodes, node_index = np.unique(query_nodes, return_inverse=True)
                    shared = np.asarray(
                        shared_mass[np.repeat(unique_nodes, len(peers)), np.tile(peers, len(unique_nodes))]
                    ).reshape(len(unique_nodes), len(peers))

                    # Exclude the focal anchor from both overlap and weighted degrees.
                    excluded = focal_weight * np.isin(unique_nodes, peers)
                    shared -= excluded[:, None]
                    shared[shared < 1e-12] = 0.0
                    query_norm = np.sqrt(1 + np.maximum(degree_mass[unique_nodes] - excluded, 0))
                    affinity = shared / (query_norm[:, None] * peer_norm)
                    votes = affinity[node_index[:, None], peer_index]
                    votes[query_nodes[:, None] == other] = 0.0

                    agreement = np.zeros(votes.shape, dtype=np.int8)
                    for index, weight in enumerate(self.role_weights):
                        agreement += weight * (query_roles[rows, index, None] == roles[None, :, index])
                    votes *= ((agreement + 2) / 12) ** 2
                    support = votes.sum(axis=1)
                    rate = (votes[:, approved].sum(axis=1) + backoff[rows]) / (support + 1)
                    scores[rows, 2 * direction] = logit(rate) - logit(backoff[rows])
                    scores[rows, 2 * direction + 1] = np.log1p(support)
        return scores


def cross_fitted_peer_features(reference: pd.DataFrame, targets: np.ndarray) -> np.ndarray:
    features = np.zeros((len(reference), len(PEER_FEATURE_NAMES)), dtype=np.float32)
    n_splits = min(5, np.bincount(targets.astype(np.intp), minlength=2).min())
    if n_splits >= 2:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=41)
        for fit_rows, held_out_rows in splitter.split(reference, targets):
            graph = PeerApproval(reference.iloc[fit_rows], targets[fit_rows])
            features[held_out_rows] = graph.score(reference.iloc[held_out_rows])
    return features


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

    def with_support(keys: pd.DataFrame, peer_features: np.ndarray, own_row: int = 0) -> pd.DataFrame:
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
        resource_ids = resource_index.get_indexer(keys["RESOURCE"])
        for column, graph in overlap.items():
            for score, values in graph.score(resource_ids, keys[column]).items():
                support[f"RESOURCE__{column}__audience_{score}"] = values
        support.update(zip(PEER_FEATURE_NAMES, peer_features.T))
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
    train_peer_features = cross_fitted_peer_features(train_df, y_train)
    train_features = with_support(train_keys, train_peer_features, own_row=1)
    model.fit(train_features, y_train)
    regularized_model.fit(train_features, y_train)
    inference_peers = PeerApproval(train_df, y_train)

    def predict(frame: pd.DataFrame) -> np.ndarray:
        if frame.empty:
            return np.empty(0, dtype=np.float64)
        features = with_support(categorical_keys(frame), inference_peers.score(frame))
        return 0.65 * model.predict_proba(features)[:, 1] + 0.35 * regularized_model.predict_proba(features)[:, 1]

    return predict(val_df), predict(test_df) if test_df is not None else None
