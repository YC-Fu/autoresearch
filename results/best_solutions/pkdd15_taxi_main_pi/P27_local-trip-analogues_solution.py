"""Predict log total duration from age-compatible historical trip prefixes."""

import os

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


# Ages are in GPS intervals. Use exact ages early, then bound the relative
# difference between the search anchor and the observation age.
AGE_ANCHORS = np.unique(np.r_[np.arange(13), (13 * 1.16 ** np.arange(62)).astype(int)])
NEIGHBORS = 192
CURRENT_VIEW_MIN_AGE = 10


def local_context(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    time = pd.to_datetime(frame["TIMESTAMP"], unit="s", utc=True).dt.tz_convert("Europe/Lisbon")
    hour = (time.dt.hour + time.dt.minute / 60).to_numpy(dtype=float, na_value=12)
    day = time.dt.dayofweek.to_numpy(dtype=float, na_value=0)
    weekday = (day < 5).astype(float)
    daily = 2 * np.pi * hour / 24
    weekly = 2 * np.pi * (day * 24 + hour) / 168
    clock = np.column_stack([
        1.45 * np.cos(daily), 1.45 * np.sin(daily),
        0.45 * np.cos(weekly), 0.45 * np.sin(weekly), 0.75 * weekday,
    ])
    call = frame["CALL_TYPE"].map({"A": 0, "B": 1, "C": 2}).fillna(3).to_numpy(dtype=int)
    source = frame["ORIGIN_CALL"].where(call == 0, frame["ORIGIN_STAND"].where(call == 1))
    return clock, call, source.to_numpy(dtype=float, na_value=np.nan)


def pack_routes(routes: np.ndarray, lengths: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    offsets = np.zeros(len(lengths), dtype=np.int64)
    offsets[1:] = np.cumsum(np.maximum(1, lengths[:-1]))
    if not lengths.all():
        routes = [route if length else [[-8.61, 41.15]]
                  for route, length in zip(routes, lengths, strict=True)]
    points = np.concatenate(routes, axis=0, dtype=np.float32)
    points -= [-8.61, 41.15]
    points *= [84.0, 111.0]  # Local longitude and latitude scales in km.
    np.nan_to_num(points, copy=False, nan=0, posinf=0, neginf=0)
    return points, offsets


def route_progress(points: np.ndarray, start: np.ndarray, age: np.ndarray) -> np.ndarray:
    """Measure age-normalized distance with six chords through the prefix."""
    previous = points[start]
    distance = np.zeros(len(start), dtype=np.float32)
    for part in range(1, 7):
        position = points[start + age * part // 6]
        distance += np.linalg.norm(position - previous, axis=1)
        previous = position
    return 1.25 * np.log1p(distance / (0.07 * np.maximum(age, 4)))


def route_features(points: np.ndarray, start: np.ndarray, age: np.ndarray) -> np.ndarray:
    """Compare origin/current position, route shape, and recent movement."""
    origin = points[start]
    current = points[start + age]
    midpoint = points[start + age // 2]
    recent = current - points[start + np.maximum(age - 4, 0)]
    return np.column_stack([
        origin / 0.90, current / 0.72, midpoint / 1.65,
        np.arcsinh(recent / 0.20) * 0.72, route_progress(points, start, age),
    ])


def current_view(features: np.ndarray) -> np.ndarray:
    """Pool trips at the same location and stage even when their origins differ."""
    return np.column_stack([features[:, 2:4], 1.5 * features[:, 6:8], features[:, -1]])


def tail_mean(sorted_seconds: np.ndarray, elapsed: np.ndarray) -> np.ndarray:
    """Fold-local mean log duration among trips surviving to each query age."""
    tail = np.r_[np.cumsum(np.log1p(sorted_seconds[::-1]))[::-1], 0.0]
    index = np.searchsorted(sorted_seconds, elapsed)
    count = len(sorted_seconds) - index
    return np.where(count, tail[index] / np.maximum(1, count), np.log1p(elapsed))


def kernel_average(
    squared_distance: np.ndarray,
    context_distance: np.ndarray,
    source_match: np.ndarray,
    eligible: np.ndarray,
    log_duration: np.ndarray,
    prior: np.ndarray,
    prior_weight: float,
    min_bandwidth: float,
    route_delta: np.ndarray | None = None,
) -> np.ndarray:
    distance = np.where(eligible, squared_distance, np.inf)
    rank = np.minimum(23, np.maximum(0, eligible.sum(axis=1) - 1) // 2)
    bandwidth = np.take_along_axis(np.sort(distance, axis=1), rank[:, None], axis=1)
    bandwidth = np.maximum(min_bandwidth ** 2, np.where(np.isfinite(bandwidth), bandwidth, 1))
    weights = np.exp(-0.5 * distance / bandwidth - 0.5 * context_distance)
    weights *= 1 + 1.25 * source_match
    # Let the broader kernel take more weight when even the closest match is remote.
    relevance = np.exp(-0.22 * np.minimum(distance.min(axis=1), 60))
    mass = weights.sum(axis=1)
    support = mass * relevance
    weighted = np.sum(weights * log_duration, axis=1) * relevance
    if route_delta is not None:
        # Fit a local slope in bandwidth units and evaluate it at the query.
        # Regularize unsupported directions and limit extrapolation off the route cloud.
        relative = np.where(eligible[:, :, None], route_delta, 0) / np.sqrt(bandwidth[:, :, None])
        mean_delta = np.sum(weights[:, :, None] * relative, axis=1) / np.maximum(mass[:, None], 1e-12)
        centered = relative - mean_delta[:, None, :]
        weighted_delta = centered * weights[:, :, None]
        gram = np.swapaxes(weighted_delta, 1, 2) @ centered
        ridge = (0.08 * mass + 8.0 / np.maximum(relevance, 1e-6))[:, None, None]
        gram += ridge * np.eye(relative.shape[-1])
        cross = np.swapaxes(weighted_delta, 1, 2) @ log_duration[:, :, None]
        slope = np.linalg.solve(gram, cross)[:, :, 0]
        correction = -np.sum(mean_delta * slope, axis=1)
        weighted += support * np.clip(correction, -0.30, 0.30)
    return (weighted + prior_weight * prior) / (support + prior_weight)


def fit_and_predict(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Build independent call-type and age indexes inside the training fold."""
    frames = [val_df] if test_df is None else [val_df, test_df]
    queries = pd.concat(frames, ignore_index=True)
    if queries.empty:
        return np.empty(0), None if test_df is None else np.empty(0)

    train_routes = train_df["POLYLINE"].to_numpy()
    train_lengths = train_df["POLYLINE"].map(len).to_numpy(dtype=int)
    train_seconds = train_df["TRAVEL_TIME"].to_numpy(dtype=float)
    train_log = np.log1p(train_seconds)
    train_clock, train_call, train_source = local_context(train_df)
    query_lengths = queries["POLYLINE"].map(len).to_numpy(dtype=int)
    query_age = np.maximum(query_lengths - 1, 0)
    elapsed = query_age * 15
    query_clock, query_call, query_source = local_context(queries)
    query_points, query_start = pack_routes(queries["POLYLINE"].to_numpy(), query_lengths)
    anchors = AGE_ANCHORS[np.searchsorted(AGE_ANCHORS, query_age, side="right") - 1]
    prediction = tail_mean(np.sort(train_seconds), elapsed)
    threads = max(1, int(os.environ.get("AUTORESEARCH_NUM_THREADS", "4")))

    for call in np.unique(query_call):
        history = np.flatnonzero((train_call == call) & (train_lengths > 0))
        if not len(history):
            continue
        query_group = np.flatnonzero((query_call == call) & (query_lengths > 0))
        if not len(query_group):
            continue
        points, start = pack_routes(train_routes[history], train_lengths[history])
        length = train_lengths[history]
        seconds = train_seconds[history]
        clock = train_clock[history]
        source = train_source[history]
        call_seconds = np.sort(seconds)
        call_prior = tail_mean(call_seconds, elapsed[query_group])
        prediction[query_group] = np.where(elapsed[query_group] <= call_seconds[-1],
                                           call_prior, prediction[query_group])

        for anchor in np.unique(anchors[query_group]):
            bucket = query_group[anchors[query_group] == anchor]
            compatible = np.flatnonzero((length > anchor) & (seconds >= 15 * anchor))
            if not len(compatible):
                continue
            k = min(NEIGHBORS, len(compatible))
            origin = points[start[compatible]]
            broad_columns = [origin / 0.75, 0.75 * clock[compatible]]
            route_tree = current_tree = None
            # Progress is a noisy discriminator over the first few GPS fixes.
            progress_scale = min(anchor / 8, 1.0)
            if anchor:
                features = route_features(points, start[compatible], anchor)
                route_tree = cKDTree(features)
                if anchor >= CURRENT_VIEW_MIN_AGE:
                    current_tree = cKDTree(current_view(features))
                broad_columns.append(progress_scale * features[:, -1])
                del features
            broad_tree = cKDTree(np.column_stack(broad_columns))
            del broad_columns

            for first in range(0, len(bucket), 128):
                rows = bucket[first:first + 128]
                age = query_age[rows, None]
                query_origin = query_points[query_start[rows]] / 0.75
                broad_columns = [query_origin, 0.75 * query_clock[rows]]
                if anchor:
                    at_anchor = route_features(query_points, query_start[rows], anchor)
                    query_features = route_features(query_points, query_start[rows], age.ravel())
                    broad_columns.append(progress_scale * at_anchor[:, -1])
                broad_query = np.column_stack(broad_columns)
                broad_idx = broad_tree.query(broad_query, k=k, eps=0.12, workers=threads)[1]
                broad = compatible[broad_idx.reshape(len(rows), k)]
                spatial = points[start[broad]] / 0.75 - query_origin[:, None]
                timing = clock[broad] - query_clock[rows, None]
                broad_distance = np.sum(spatial ** 2, axis=2) + 0.56 * np.sum(timing ** 2, axis=2)
                if anchor:
                    broad_age = np.minimum(age, length[broad] - 1)
                    progress = route_progress(points, start[broad].ravel(), broad_age.ravel())
                    progress_delta = progress.reshape(len(rows), k) - query_features[:, None, -1]
                    broad_distance += (progress_scale * progress_delta) ** 2
                prior = kernel_average(
                    broad_distance,
                    0.44 * np.sum(timing ** 2, axis=2),
                    source[broad] == query_source[rows, None],
                    (seconds[broad] >= elapsed[rows, None]) & (length[broad] > age),
                    train_log[history[broad]], prediction[rows], 3.0, 0.28,
                )
                if route_tree is None:
                    prediction[rows] = prior
                    continue

                if current_tree is not None:
                    current_idx = current_tree.query(
                        current_view(at_anchor), k=k, eps=0.15, workers=threads,
                    )[1]
                    neighbors = compatible[current_idx.reshape(len(rows), k)]
                    eligible = (seconds[neighbors] >= elapsed[rows, None]) & (length[neighbors] > age)
                    exact_age = np.minimum(age, length[neighbors] - 1)
                    routes = route_features(points, start[neighbors].ravel(), exact_age.ravel())
                    current_routes = current_view(routes).reshape(len(rows), k, -1)
                    delta = current_routes - current_view(query_features)[:, None]
                    timing = clock[neighbors] - query_clock[rows, None]
                    origin_delta = points[start[neighbors]] - query_points[query_start[rows], None]
                    context_distance = np.sum(timing ** 2, axis=2) + np.sum((origin_delta / 3.0) ** 2, axis=2)
                    current_estimate = kernel_average(
                        np.sum(delta ** 2, axis=2), context_distance,
                        source[neighbors] == query_source[rows, None], eligible,
                        train_log[history[neighbors]], prior, 10.0, 0.20,
                    )
                    # Introduce the current-location estimate through the fallback,
                    # so dense full-route neighborhoods retain their influence.
                    share = np.minimum((query_age[rows] - CURRENT_VIEW_MIN_AGE + 1) / 20, 1.0)
                    prior += share * (current_estimate - prior)

                route_idx = route_tree.query(at_anchor, k=k, eps=0.15, workers=threads)[1]
                neighbors = compatible[route_idx.reshape(len(rows), k)]
                eligible = (seconds[neighbors] >= elapsed[rows, None]) & (length[neighbors] > age)
                exact_age = np.minimum(age, length[neighbors] - 1)
                routes = route_features(points, start[neighbors].ravel(), exact_age.ravel())
                delta = routes.reshape(len(rows), k, -1) - query_features[:, None]
                timing = clock[neighbors] - query_clock[rows, None]
                prediction[rows] = kernel_average(
                    np.sum(delta ** 2, axis=2), np.sum(timing ** 2, axis=2),
                    source[neighbors] == query_source[rows, None], eligible,
                    train_log[history[neighbors]], prior, 9.0 if anchor < 5 else 4.0, 0.20,
                    route_delta=delta,
                )
            del broad_tree, route_tree, current_tree
        del points

    prediction = np.maximum(np.expm1(prediction), elapsed)
    return prediction[:len(val_df)], None if test_df is None else prediction[len(val_df):]
