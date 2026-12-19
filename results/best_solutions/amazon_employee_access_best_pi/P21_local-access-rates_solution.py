"""Categorical agreement kernels for employee access requests."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


TARGET = "ACTION"
RESOURCE = "RESOURCE"
MANAGER = "MGR_ID"
ROLLUP_1 = "ROLE_ROLLUP_1"
ROLLUP_2 = "ROLE_ROLLUP_2"
DEPARTMENT = "ROLE_DEPTNAME"
TITLE = "ROLE_TITLE"
DESCRIPTION = "ROLE_FAMILY_DESC"
FAMILY = "ROLE_FAMILY"
FEATURE_COLUMNS = [RESOURCE, MANAGER, ROLLUP_1, ROLLUP_2, DEPARTMENT, TITLE, DESCRIPTION, FAMILY]

# Each term contributes its weight for joint categorical agreement. The
# aggregate weights reflect cumulative evidence from overlapping matches.
ROLE_KERNEL = (
    ((ROLLUP_2, DEPARTMENT), 0.10),
    ((DEPARTMENT, FAMILY), 0.15),
    ((TITLE, DESCRIPTION), 0.20),
    ((DEPARTMENT, TITLE, DESCRIPTION), 0.30),
    ((ROLLUP_2, DEPARTMENT, TITLE, DESCRIPTION), 0.25),
)
RESOURCE_KERNEL = (
    ((RESOURCE, ROLLUP_1), 0.03),
    ((RESOURCE, ROLLUP_2), 0.06),
    ((RESOURCE, DEPARTMENT), 0.09),
    ((RESOURCE, FAMILY), 0.05),
    ((RESOURCE, TITLE), 0.10),
    ((RESOURCE, DESCRIPTION), 0.14),
    ((RESOURCE, MANAGER), 0.20),
    ((RESOURCE, DEPARTMENT, TITLE, DESCRIPTION), 0.15),
    ((RESOURCE, MANAGER, TITLE, DESCRIPTION), 0.18),
)
MANAGER_KERNEL = (
    ((MANAGER, ROLLUP_2), 0.08),
    ((MANAGER, DEPARTMENT), 0.15),
    ((MANAGER, FAMILY), 0.07),
    ((MANAGER, TITLE), 0.17),
    ((MANAGER, DESCRIPTION), 0.23),
    ((MANAGER, DEPARTMENT, TITLE, DESCRIPTION), 0.30),
)


# Compare each anchor/profile intersection with both of its disjoint margins.
CONTRAST_PROFILES = {
    RESOURCE: (
        (ROLLUP_2,),
        (DEPARTMENT,),
        (DEPARTMENT, FAMILY),
        (TITLE, DESCRIPTION),
        (ROLLUP_2, DEPARTMENT, TITLE, DESCRIPTION),
        (MANAGER,),
        (MANAGER, TITLE, DESCRIPTION),
    ),
    MANAGER: (
        (DEPARTMENT,),
        (TITLE, DESCRIPTION),
        (ROLLUP_2, DEPARTMENT, TITLE, DESCRIPTION),
    ),
}


def _lookup_stats(reference, query, columns):
    counts = reference.groupby(list(columns), sort=False)[TARGET].agg(["size", "sum"])
    if len(columns) == 1:
        keys = pd.Index(query[columns[0]])
    else:
        keys = pd.MultiIndex.from_frame(query[list(columns)])
    return counts.reindex(keys, fill_value=0).to_numpy(dtype=np.float64).T


def _peer_features(reference, query, anchor, context, prior):
    """Pool anchor approval rates through shared request contexts."""
    edges = reference.groupby([anchor, *context], sort=False)[TARGET].agg(["size", "sum"])
    anchor_codes, anchors = pd.factorize(edges.index.get_level_values(anchor), sort=False)
    context_keys = edges.index.droplevel(anchor)
    context_codes, contexts = context_keys.factorize(sort=False)

    support = edges["size"].to_numpy(dtype=np.float64)
    anchor_support = np.bincount(anchor_codes, weights=support)
    anchor_approvals = np.bincount(anchor_codes, weights=edges["sum"].to_numpy())
    anchor_rates = (anchor_approvals + 8 * prior) / (anchor_support + 8)

    # Square roots temper repeat requests. Normalize each context so common
    # profiles contribute less weight per shared edge.
    edge_weight = np.sqrt(support)
    context_mass = np.bincount(context_codes, weights=edge_weight)
    context_rate_mass = np.bincount(context_codes, weights=edge_weight * anchor_rates[anchor_codes])
    peer_mass = np.maximum(context_mass[context_codes] - edge_weight, 0)
    peer_rate_mass = context_rate_mass[context_codes] - edge_weight * anchor_rates[anchor_codes]
    path_weight = edge_weight / context_mass[context_codes]
    anchor_peer_mass = np.bincount(anchor_codes, weights=path_weight * peer_mass)
    anchor_peer_rate_mass = np.bincount(anchor_codes, weights=path_weight * peer_rate_mass)
    anchor_peer_rate = (anchor_peer_rate_mass + 3 * prior) / (anchor_peer_mass + 3)

    anchor_index = anchors.get_indexer(query[anchor])
    query_context = pd.Index(query[context[0]]) if len(context) == 1 else pd.MultiIndex.from_frame(query[list(context)])
    context_index = contexts.get_indexer(query_context)
    query_edge_weight = np.sqrt(
        edges["size"].reindex(pd.MultiIndex.from_frame(query[[anchor, *context]]), fill_value=0).to_numpy()
    )

    # Position -1 maps to the zero-mass or prior fallback appended below.
    direct_mass = np.maximum(np.append(context_mass, 0)[context_index] - query_edge_weight, 0)
    own_rate = np.append(anchor_rates, prior)[anchor_index]
    direct_rate_mass = np.append(context_rate_mass, 0)[context_index] - query_edge_weight * own_rate
    direct_rate = (direct_rate_mass + 3 * prior) / (direct_mass + 3)
    pooled_rate = np.append(anchor_peer_rate, prior)[anchor_index]
    pooled_mass = np.append(anchor_peer_mass, 0)[anchor_index]
    return logit(direct_rate), np.log1p(direct_mass), logit(pooled_rate), np.log1p(pooled_mass)


ROLE_AGREEMENT = ((ROLLUP_2, 1), (DEPARTMENT, 3), (TITLE, 2), (DESCRIPTION, 3), (FAMILY, 1))


def _incidence_graph(reference):
    """Build a binary resource-manager graph from one reference fold."""
    resource_codes, resources = pd.factorize(reference[RESOURCE], sort=False)
    manager_codes, managers = pd.factorize(reference[MANAGER], sort=False)
    incidence = csr_matrix(
        (np.ones(len(reference), dtype=np.float32), (resource_codes, manager_codes)),
        shape=(len(resources), len(managers)),
    )
    incidence.data.fill(1)
    return {RESOURCE: resources, MANAGER: managers}, incidence


def _graph_agreement(incidence):
    """Compute shared-anchor mass with smaller votes from common anchors."""
    anchor_weight = 1 / np.sqrt(np.asarray(incidence.sum(axis=0)).ravel())
    weighted_incidence = incidence.multiply(anchor_weight).tocsr()
    shared_mass = weighted_incidence @ incidence.T
    degree_mass = np.asarray(weighted_incidence.sum(axis=1)).ravel()
    return anchor_weight, shared_mass, degree_mass


def _agreement_band_features(reference, query, anchor, other_anchor, backoff, graph):
    """Summarize role and graph agreement across the opposite anchor."""
    columns, weights = zip(*ROLE_AGREEMENT)
    reference_roles = reference[list(columns)].to_numpy()
    query_roles = query[list(columns)].to_numpy()
    nodes, incidence = graph
    if anchor == RESOURCE:
        incidence = incidence.T.tocsr()
    anchor_weight, shared_mass, degree_mass = _graph_agreement(incidence)
    reference_other = nodes[other_anchor].get_indexer(reference[other_anchor])
    query_other = nodes[other_anchor].get_indexer(query[other_anchor])
    targets = reference[TARGET].to_numpy(dtype=bool)
    anchor_positions = dict(zip(nodes[anchor], range(len(nodes[anchor]))))
    reference_groups = reference.groupby(anchor, sort=False).indices
    counts = np.zeros((len(query), 3))
    approvals = np.zeros_like(counts)
    closest_approval = np.zeros(len(query))
    closest_denial = np.zeros(len(query))
    graph_support = np.zeros((len(query), 2))
    graph_approvals = np.zeros_like(graph_support)

    for key, query_rows in query.groupby(anchor, sort=False).indices.items():
        reference_rows = reference_groups.get(key)
        if reference_rows is None:
            continue
        roles = reference_roles[reference_rows]
        other = reference_other[reference_rows]
        approved = targets[reference_rows]
        peers, peer_index, peer_counts = np.unique(other, return_inverse=True, return_counts=True)
        common_weight = anchor_weight[anchor_positions[key]]
        peer_degree = np.maximum(degree_mass[peers] - common_weight, 0)
        repeat_shrinkage = np.sqrt(peer_counts)
        # Bound pairwise workspace even for the most frequent anchors.
        batch_size = max(1, 262_144 // len(reference_rows))
        for start in range(0, len(query_rows), batch_size):
            rows = query_rows[start:start + batch_size]
            scores = np.zeros((len(rows), len(reference_rows)), dtype=np.int8)
            for index, weight in enumerate(weights):
                scores += weight * (query_roles[rows, index, None] == roles[None, :, index])

            eligible = query_other[rows, None] != other
            closest_approval[rows] = np.max(scores, axis=1, where=eligible & approved, initial=0)
            closest_denial[rows] = np.max(scores, axis=1, where=eligible & ~approved, initial=0)
            bands = (scores >= 4).astype(np.int8) + (scores >= 7)
            bins = (bands + 3 * np.arange(len(rows))[:, None])[eligible]
            counts[rows] = np.bincount(bins, minlength=3 * len(rows)).reshape(-1, 3)
            approvals[rows] = np.bincount(
                bins, weights=np.broadcast_to(approved, eligible.shape)[eligible], minlength=3 * len(rows)
            ).reshape(-1, 3)

            known = query_other[rows] >= 0
            known_rows = rows[known]
            if not len(known_rows):
                continue
            query_nodes = query_other[known_rows]
            unique_nodes, node_index = np.unique(query_nodes, return_inverse=True)
            shares_anchor = np.isin(unique_nodes, peers)
            shared = np.asarray(
                shared_mass[np.repeat(unique_nodes, len(peers)), np.tile(peers, len(unique_nodes))]
            ).reshape(len(unique_nodes), len(peers))

            # Remove the common anchor before measuring affinity. A pseudo-count
            # in each norm reduces the weight of poorly supported similarities.
            excluded_mass = common_weight * shares_anchor
            shared = np.maximum(shared - excluded_mass[:, None], 0)
            query_degree = np.maximum(degree_mass[unique_nodes] - excluded_mass, 0)
            normalizer = np.sqrt((1 + query_degree[:, None]) * (1 + peer_degree))
            affinity = shared / (normalizer * repeat_shrinkage)
            votes = affinity[node_index[:, None], peer_index] * (query_nodes[:, None] != other)
            role_votes = votes * ((scores[known] + 2) / 12) ** 2
            for column, vote_weights in enumerate((votes, role_votes)):
                graph_support[known_rows, column] = vote_weights.sum(axis=1)
                graph_approvals[known_rows, column] = vote_weights[:, approved].sum(axis=1)

    rates = (approvals + 4 * backoff[:, None]) / (counts + 4)
    graph_rates = (graph_approvals + backoff[:, None]) / (graph_support + 1)
    return (
        logit(rates) - logit(backoff[:, None]),
        np.log1p(counts),
        closest_approval,
        closest_denial,
        logit(graph_rates) - logit(backoff[:, None]),
        np.log1p(graph_support),
    )


def _neighborhood_features(reference: pd.DataFrame, query: pd.DataFrame) -> np.ndarray:
    prior = (reference[TARGET].sum() + 0.5) / (len(reference) + 1)
    features = []
    stats = {}

    def lookup(columns):
        key = tuple(sorted(columns))
        if key not in stats:
            stats[key] = _lookup_stats(reference, query, columns)
        return stats[key]

    marginal_rates = {}
    for column in FEATURE_COLUMNS:
        support, approvals = lookup((column,))
        rate = (approvals + 8 * prior) / (support + 8)
        marginal_rates[column] = rate
        features.extend((logit(rate), np.log1p(support)))

    role_prior = np.mean([marginal_rates[column] for column in (DEPARTMENT, TITLE, DESCRIPTION, FAMILY)], axis=0)
    role_rate = role_prior
    for kernel, anchor, smoothing in (
        (ROLE_KERNEL, None, 6.0),
        (RESOURCE_KERNEL, RESOURCE, 2.0),
        (MANAGER_KERNEL, MANAGER, 3.0),
    ):
        backoff = role_prior if anchor is None else (marginal_rates[anchor] + role_rate) / 2
        weighted_support = np.zeros(len(query))
        weighted_approvals = np.zeros(len(query))
        for columns, weight in kernel:
            support, approvals = lookup(columns)
            weighted_support += weight * support
            weighted_approvals += weight * approvals
            local_rate = (approvals + 4 * backoff) / (support + 4)
            features.extend((logit(local_rate) - logit(backoff), np.log1p(support)))

        rate = (weighted_approvals + smoothing * backoff) / (weighted_support + smoothing)
        signal = logit(rate) - logit(prior)
        reliability = weighted_support / (weighted_support + smoothing)
        features.extend((logit(rate), np.log1p(weighted_support), reliability * signal))
        if anchor is None:
            role_rate = rate

    for anchor, profiles in CONTRAST_PROFILES.items():
        anchor_support, anchor_approvals = lookup((anchor,))
        for profile in profiles:
            profile_support, profile_approvals = lookup(profile)
            joint_support, joint_approvals = lookup((anchor, *profile))

            # Both comparison populations exclude the intersection. A small
            # common prior keeps contrasts finite when either margin is empty.
            anchor_outside = anchor_support - joint_support
            profile_outside = profile_support - joint_support
            anchor_rate = (anchor_approvals - joint_approvals + 8 * prior) / (anchor_outside + 8)
            profile_rate = (profile_approvals - joint_approvals + 8 * prior) / (profile_outside + 8)
            backoff = (anchor_rate + profile_rate) / 2
            joint_rate = (joint_approvals + 3 * backoff) / (joint_support + 3)

            # Compare overlap with the expected count under independence.
            expected = anchor_support * profile_support / len(reference)
            reliability = joint_support / (joint_support + 3)
            features.extend((
                logit(joint_rate) - logit(backoff),
                logit(anchor_rate) - logit(marginal_rates[anchor]),
                logit(profile_rate),
                np.log1p(joint_support) - np.log1p(expected),
                reliability * (logit(joint_rate) - logit(prior)),
                (1 - reliability) * (logit(profile_rate) - logit(prior)),
            ))

    for anchor, context in (
        (RESOURCE, (MANAGER,)),
        (RESOURCE, (DEPARTMENT, TITLE, DESCRIPTION)),
        (MANAGER, (RESOURCE,)),
        (MANAGER, (DEPARTMENT, TITLE, DESCRIPTION)),
    ):
        features.extend(_peer_features(reference, query, anchor, context, prior))

    graph = _incidence_graph(reference)
    for anchor, other_anchor in ((RESOURCE, MANAGER), (MANAGER, RESOURCE)):
        backoff = (marginal_rates[anchor] + role_rate) / 2
        features.extend(_agreement_band_features(reference, query, anchor, other_anchor, backoff, graph))

    return np.column_stack(features)


def fit_and_predict(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Fit local approval rates and combine them into fold-local probabilities."""
    targets = train_df[TARGET].to_numpy()
    if np.unique(targets).size < 2:
        prior = (targets.sum() + 0.5) / (len(targets) + 1)
        test_preds = np.full(len(test_df), prior) if test_df is not None else None
        return np.full(len(val_df), prior), test_preds

    oof_features = None
    splitter = KFold(n_splits=min(5, len(train_df)), shuffle=True, random_state=41)
    for reference_rows, held_out_rows in splitter.split(train_df):
        held_out_features = _neighborhood_features(train_df.iloc[reference_rows], train_df.iloc[held_out_rows])
        if oof_features is None:
            oof_features = np.empty((len(train_df), held_out_features.shape[1]))
        oof_features[held_out_rows] = held_out_features

    linear_model = make_pipeline(StandardScaler(), LogisticRegression(C=0.2, max_iter=300))
    support_model = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=220,
        max_leaf_nodes=7,
        min_samples_leaf=80,
        max_bins=63,
        l2_regularization=5.0,
        early_stopping=False,
    )

    def predict(frame: pd.DataFrame) -> np.ndarray:
        if frame.empty:
            return np.empty(0, dtype=np.float64)
        features = _neighborhood_features(train_df, frame)
        linear_score = linear_model.decision_function(features)
        support_score = support_model.decision_function(features)
        return expit(0.65 * linear_score + 0.35 * support_score)

    threads = int(os.environ.get("AUTORESEARCH_NUM_THREADS", "4"))
    with threadpool_limits(limits=threads):
        linear_model.fit(oof_features, targets)
        support_model.fit(oof_features, targets)
        return predict(val_df), predict(test_df) if test_df is not None else None
