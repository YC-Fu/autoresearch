"""Predict taxi trip duration with fold-local historical prefix analogues."""

import os

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


AGE_EDGES = np.r_[np.arange(9), np.unique(np.round(9 * 1.22 ** np.arange(42))).astype(int)]
MAX_TRIPS_PER_BAND = 180_000
PORTO = np.array([-8.61, 41.15])
KM_PER_DEGREE = np.array([83.8, 111.2])
CONTEXT_SLOPE_SCALE = np.array([0.70, 0.70, 0.55, 0.55, 0.45, 0.45, 0.45, 0.45])
ROUTE_SLOPE_SCALE = np.array([0.70, 0.70, 0.55, 0.55, 0.65, 0.65, 0.55])
MOTION_SLOPE_SCALE = np.ones(10)


def pickup_positions(paths: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    pickup = np.full((len(paths), 2), np.nan)
    visible = np.flatnonzero(lengths)
    pickup[visible] = np.array([paths[i][0] for i in visible]).reshape(-1, 2)
    return (pickup - PORTO) * KM_PER_DEGREE


def calendar_features(frame: pd.DataFrame) -> np.ndarray:
    local = pd.to_datetime(frame["TIMESTAMP"], unit="s", utc=True).dt.tz_convert("Europe/Lisbon")
    hour = local.dt.hour.to_numpy() + local.dt.minute.to_numpy() / 60.0
    weekday = local.dt.dayofweek.to_numpy()
    daily = 2 * np.pi * hour / 24
    weekly = 2 * np.pi * (weekday + hour / 24) / 7
    return np.nan_to_num(np.column_stack([
        0.85 * np.cos(daily), 0.85 * np.sin(daily),
        0.30 * np.cos(weekly), 0.30 * np.sin(weekly), 0.65 * (weekday >= 5),
    ]))


def context_features(pickup: np.ndarray, calendar: np.ndarray, ages: np.ndarray) -> np.ndarray:
    return np.column_stack([pickup / 1.2, calendar, np.log1p(ages) / 0.20])


def motion_features(
    paths: np.ndarray, ages: np.ndarray, pickup: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    # Sample the whole prefix and use finer spacing near the current point.
    # At young ages the whole-prefix landmarks include every visible point.
    landmark_ticks = ages[:, None] * np.arange(1, 9) // 8
    recent_ticks = np.maximum(ages[:, None] - np.arange(4, 0, -1), 0)
    preceding_ticks = np.maximum(ages[:, None] - np.arange(12, 4, -2), 0)
    ticks = np.column_stack([landmark_ticks, preceding_ticks, recent_ticks])
    sampled = np.array([path[index] for path, index in zip(paths, ticks, strict=True)])
    sampled = (sampled - PORTO) * KM_PER_DEGREE
    landmarks = sampled[:, :8]
    current = landmarks[:, -1]
    recent = np.concatenate([sampled[:, -4:], current[:, None]], axis=1)
    recent_vector = recent[:, -1] - recent[:, 0]
    recent_distance = np.linalg.norm(recent_vector, axis=1)
    heading = recent_vector / np.maximum(recent_distance, 0.18)[:, None]

    route = np.concatenate([pickup[:, None], landmarks], axis=1)
    route_steps = np.linalg.norm(np.diff(route, axis=1), axis=2)
    route_time = np.diff(landmark_ticks, axis=1, prepend=0)
    stopped = (route_time * (route_steps < 0.035)).sum(axis=1) / ages
    path_distance = route_steps.sum(axis=1)
    path_speed = path_distance / (0.10 * ages)
    segment_speed = route_steps / (0.10 * np.maximum(route_time, 1))
    rms_speed = np.sqrt((route_time * segment_speed ** 2).sum(axis=1) / ages)
    cumulative_distance = np.cumsum(route_steps, axis=1)
    first_speed = cumulative_distance[:, 3] / (0.10 * np.maximum(landmark_ticks[:, 3], 1))

    recent_steps = np.linalg.norm(np.diff(recent, axis=1), axis=2)
    recent_age = np.minimum(ages, 4)
    recent_path_distance = recent_steps.sum(axis=1)
    recent_speed = recent_path_distance / (0.10 * recent_age)
    # Count the consecutive ticks near the current position, ignoring repeated
    # padding at the beginning of prefixes shorter than one minute.
    near_current = np.linalg.norm(recent[:, :-1] - current[:, None], axis=2) < 0.035
    stopped_recently = np.minimum(np.cumprod(near_current[:, ::-1], axis=1).sum(axis=1), recent_age)

    preceding = sampled[:, 8:13]
    preceding_steps = np.linalg.norm(np.diff(preceding, axis=1), axis=2)
    preceding_age = np.clip(ages - 4, 0, 8)
    preceding_speed = preceding_steps.sum(axis=1) / (0.10 * np.maximum(preceding_age, 1))
    # Fade in the speed contrast when only a few ticks precede the last minute.
    speed_change = (np.log1p(recent_speed) - np.log1p(preceding_speed)) * np.minimum(preceding_age / 4, 1)
    preceding_near = np.linalg.norm(preceding[:, :-1] - current[:, None], axis=2) < 0.035
    extension = np.cumprod(preceding_near[:, ::-1], axis=1).sum(axis=1) * 2
    extended_dwell = np.minimum(extension, preceding_age) * (stopped_recently == 4) / 8

    midpoint = landmarks[:, 3]
    progress = np.column_stack([
        np.linalg.norm(midpoint - pickup, axis=1),
        np.linalg.norm(current - midpoint, axis=1),
    ])
    displacement = current - pickup
    net_distance = np.linalg.norm(displacement, axis=1)
    half_displacement = midpoint - pickup
    bend = (displacement[:, 0] * half_displacement[:, 1] -
            displacement[:, 1] * half_displacement[:, 0]) / np.maximum(net_distance, 0.25)
    route_geometry = np.column_stack([
        current / 0.9, 0.65 * heading, 0.7 * np.log1p(progress), 0.70 * np.arcsinh(bend / 0.55),
    ])
    movement = np.column_stack([
        1.10 * np.log1p(path_speed), 0.75 * np.log1p(recent_speed),
        1.25 * stopped, 0.85 * stopped_recently / recent_age,
        0.65 * net_distance / np.maximum(path_distance, 0.18),
        0.55 * recent_distance / np.maximum(recent_path_distance, 0.18),
        0.65 * np.log1p(np.maximum(rms_speed - path_speed, 0.0)),
        0.85 * (np.log1p(first_speed) - np.log1p(path_speed)),
        0.65 * speed_change, 0.75 * extended_dwell,
    ])
    return route_geometry, movement


def duration_prior(seconds: np.ndarray, log_duration: np.ndarray, elapsed: np.ndarray) -> np.ndarray:
    """Mean historical log-duration conditioned on the trip reaching the query age."""
    if not seconds.size:
        return np.log1p(elapsed)
    order = np.argsort(seconds)
    start = np.searchsorted(seconds[order], elapsed)
    totals = np.r_[np.cumsum(log_duration[order][::-1])[::-1], 0.0]
    return totals[start] / np.maximum(len(seconds) - start, 1)


def local_adjustment(
    offsets: np.ndarray, weights: np.ndarray, targets: np.ndarray,
    means: np.ndarray, bandwidth: np.ndarray, slope_scale: np.ndarray,
) -> np.ndarray:
    """Estimate the query-centered correction from a regularized local slope."""
    offsets = offsets * slope_scale / bandwidth[:, None, None]
    mean_offset = np.einsum("nk,nkd->nd", weights, offsets)
    centered = offsets - mean_offset[:, None, :]
    weighted = weights[:, :, None] * centered
    covariance = np.einsum("nki,nkj->nij", weighted, centered)
    # Increase shrinkage when the kernel weight falls on only a few prefixes.
    ridge = 0.08 + 1.5 * np.sum(weights ** 2, axis=1)
    covariance += ridge[:, None, None] * np.eye(offsets.shape[-1])
    cross = np.einsum("nkd,nk->nd", weighted, targets - means[:, None])
    slope = np.linalg.solve(covariance, cross[:, :, None])[:, :, 0]
    return np.clip(-np.einsum("nd,nd->n", mean_offset, slope), -0.20, 0.20)


def neighbor_mean(
    history: np.ndarray,
    queries: np.ndarray,
    log_duration: np.ndarray,
    seconds: np.ndarray,
    exposure: np.ndarray,
    stands: np.ndarray,
    query_stands: np.ndarray,
    elapsed: np.ndarray,
    threads: int,
    local: bool,
    geometry_dimensions: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate a log-duration mean and the available close-neighbor support."""
    distance, indices = cKDTree(history, leafsize=32).query(
        queries, k=np.arange(1, min(len(history), 96 if local else 192) + 1),
        eps=0.12, workers=threads,
    )
    different_stand = (stands[indices] > 0) & (query_stands[:, None] > 0)
    different_stand &= stands[indices] != query_stands[:, None]
    squared_distance = distance ** 2 + 0.55 * different_stand
    bandwidth_rank = min(distance.shape[1] - 1, 31 if local else 79)
    bandwidth = np.maximum(distance[:, bandwidth_rank] * 0.70, 0.28 if local else 0.48)
    eligible_exposure = exposure[indices] * (seconds[indices] >= elapsed[:, None])
    weights = np.exp(-0.5 * squared_distance / bandwidth[:, None] ** 2) * eligible_exposure
    total = weights.sum(axis=1)
    kernel = weights / np.maximum(total[:, None], 1e-300)
    neighbor_targets = log_duration[indices]
    estimate = (kernel * neighbor_targets).sum(axis=1)
    slope_scale = CONTEXT_SLOPE_SCALE
    if geometry_dimensions is not None:
        slope_scale = np.concatenate([
            CONTEXT_SLOPE_SCALE, ROUTE_SLOPE_SCALE[:geometry_dimensions], MOTION_SLOPE_SCALE,
        ])
    estimate += local_adjustment(
        history[indices] - queries[:, None, :], kernel, neighbor_targets, estimate,
        bandwidth, slope_scale,
    )
    close_support = (np.exp(-0.5 * squared_distance / 0.85 ** 2) * eligible_exposure).sum(axis=1)
    if geometry_dimensions is not None:
        effective_neighbors = 1 / np.maximum(np.sum(kernel ** 2, axis=1), 1e-300)
        close_support = np.minimum(close_support, effective_neighbors)
    return estimate, np.where(total > 0, close_support, -1.0)


def fit_and_predict(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Build historical prefix indices and predict each requested row in order."""
    threads = max(1, int(os.environ.get("AUTORESEARCH_NUM_THREADS", "4")))
    queries = val_df if test_df is None else pd.concat([val_df, test_df], ignore_index=True)
    if queries.empty:
        return np.empty(0), None if test_df is None else np.empty(0)

    train_paths = train_df["POLYLINE"].to_numpy()
    train_lengths = train_df["POLYLINE"].map(len).to_numpy(dtype=int)
    train_pickup = pickup_positions(train_paths, train_lengths)
    train_calendar = calendar_features(train_df)
    train_type = train_df["CALL_TYPE"].fillna("").to_numpy()
    train_stand = train_df["ORIGIN_STAND"].fillna(0).to_numpy()
    train_seconds = train_df["TRAVEL_TIME"].to_numpy()
    train_log = np.log1p(train_seconds)

    query_paths = queries["POLYLINE"].to_numpy()
    query_lengths = queries["POLYLINE"].map(len).to_numpy(dtype=int)
    query_ages = np.maximum(query_lengths - 1, 0)
    elapsed = 15 * query_ages
    query_pickup = pickup_positions(query_paths, query_lengths)
    query_context = context_features(query_pickup, calendar_features(queries), query_ages)
    query_type = queries["CALL_TYPE"].fillna("").to_numpy()
    query_stand = queries["ORIGIN_STAND"].fillna(0).to_numpy()
    has_pickup = np.isfinite(query_pickup).all(axis=1)
    estimates = np.full(len(queries), np.nan)

    in_transit = train_seconds > 0
    train_with_pickup = np.isfinite(train_pickup).all(axis=1) & in_transit
    band_numbers = np.searchsorted(AGE_EDGES, query_ages, side="right") - 1
    for band in np.unique(band_numbers[has_pickup]):
        low = AGE_EDGES[band]
        high = AGE_EDGES[band + 1] if band + 1 < len(AGE_EDGES) else train_lengths.max(initial=0)
        width = max(1, high - low)
        available = np.flatnonzero(train_with_pickup & (train_lengths > low))
        if not available.size:
            continue
        rows = np.flatnonzero(has_pickup & (band_numbers == band))
        rng = np.random.default_rng(948 + band)
        if len(available) > MAX_TRIPS_PER_BAND:
            available = np.sort(rng.choice(available, size=MAX_TRIPS_PER_BAND, replace=False))
        # Each trip contributes one draw from its eligible ticks, weighted by their count.
        ticks = np.minimum(train_lengths[available] - low, width)
        ages = low + rng.integers(ticks)
        exposure = ticks / width
        history_context = context_features(train_pickup[available], train_calendar[available], ages)
        if low > 0:
            history_geometry, history_movement = motion_features(
                train_paths[available], ages, train_pickup[available],
            )
            query_geometry, query_movement = motion_features(
                query_paths[rows], query_ages[rows], query_pickup[rows],
            )
            history_route = np.column_stack([history_context, history_geometry, 0.75 * history_movement])
            query_route = np.column_stack([query_context[rows], query_geometry, 0.75 * query_movement])
            # Pool on relative motion when the absolute route has few neighbours.
            context_scale = np.array([0.55, 0.55, 0.75, 0.75, 0.75, 0.75, 0.75, 1.0])
            history_pace = np.column_stack([history_context * context_scale, history_movement])
            query_pace = np.column_stack([query_context[rows] * context_scale, query_movement])
            # Nearby taxis can share completion patterns even when they started
            # on different streets. Keep age, heading and pace in this search.
            current_context_scale = np.array([0.15, 0.15, 0.60, 0.60, 0.60, 0.60, 0.60, 1.0])
            history_current = np.column_stack([
                history_context * current_context_scale, history_geometry[:, :4], history_movement,
            ])
            query_current = np.column_stack([
                query_context[rows] * current_context_scale, query_geometry[:, :4], query_movement,
            ])
            endpoint_weight = -np.expm1(-np.linalg.norm(
                0.9 * query_geometry[:, :2] - query_pickup[rows], axis=1,
            ) / 0.8)
            has_history_route = np.isfinite(history_route).all(axis=1)
            has_query_route = np.isfinite(query_route).all(axis=1)

        history_type = train_type[available]
        for call_type in np.unique(query_type[rows]):
            query_rows = query_type[rows] == call_type
            row_ids = rows[query_rows]
            history_rows = history_type == call_type
            if history_rows.sum() < 8:
                history_rows = np.ones(len(available), dtype=bool)
            training_ids = available[history_rows]
            broad, support = neighbor_mean(
                history_context[history_rows], query_context[row_ids], train_log[training_ids],
                train_seconds[training_ids], exposure[history_rows], train_stand[training_ids],
                query_stand[row_ids], elapsed[row_ids], threads, local=False,
            )
            estimates[row_ids] = np.where(support >= 0, broad, np.nan)
            if low == 0:
                continue

            motion_history_rows = history_rows & has_history_route
            motion_query_rows = query_rows & has_query_route
            if not motion_history_rows.any() or not motion_query_rows.any():
                continue
            motion_ids = available[motion_history_rows]
            row_ids = rows[motion_query_rows]
            pace, pace_support = neighbor_mean(
                history_pace[motion_history_rows], query_pace[motion_query_rows], train_log[motion_ids],
                train_seconds[motion_ids], exposure[motion_history_rows], train_stand[motion_ids],
                query_stand[row_ids], elapsed[row_ids], threads, local=False, geometry_dimensions=0,
            )
            current, current_support = neighbor_mean(
                history_current[motion_history_rows], query_current[motion_query_rows], train_log[motion_ids],
                train_seconds[motion_ids], exposure[motion_history_rows], train_stand[motion_ids],
                query_stand[row_ids], elapsed[row_ids], threads, local=False, geometry_dimensions=4,
            )
            local, support = neighbor_mean(
                history_route[motion_history_rows], query_route[motion_query_rows], train_log[motion_ids],
                train_seconds[motion_ids], exposure[motion_history_rows], train_stand[motion_ids],
                query_stand[row_ids], elapsed[row_ids], threads, local=True,
                geometry_dimensions=history_geometry.shape[1],
            )
            broad = estimates[row_ids]
            pace_strength = np.maximum(pace_support, 0)
            current_strength = np.maximum(current_support, 0) * endpoint_weight[motion_query_rows]
            context_strength = 12 * np.isfinite(broad)
            total_strength = context_strength + pace_strength + current_strength
            pooled = (context_strength * np.nan_to_num(broad) + pace_strength * pace +
                      current_strength * current) / np.maximum(total_strength, 1e-300)
            broad = np.where(total_strength > 0, pooled, broad)
            strength = np.maximum(support, 0)
            share = strength / (strength + 12)
            mixed = np.where(np.isfinite(broad), broad + share * (local - broad), local)
            estimates[row_ids] = np.where(support >= 0, mixed, broad)

    missing = ~np.isfinite(estimates)
    for call_type in np.unique(query_type[missing]):
        rows = missing & (query_type == call_type)
        same_type = in_transit & (train_type == call_type)
        if same_type.sum() < 8:
            same_type = in_transit
        estimates[rows] = duration_prior(train_seconds[same_type], train_log[same_type], elapsed[rows])

    predictions = np.maximum(np.expm1(estimates), elapsed)
    split = len(val_df)
    return predictions[:split], None if test_df is None else predictions[split:]
