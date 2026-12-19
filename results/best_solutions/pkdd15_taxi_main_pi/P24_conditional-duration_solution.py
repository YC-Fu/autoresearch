"""Snapshot-weighted discrete-time completion hazards for taxi prefixes."""

import os

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import gaussian_filter, map_coordinates
from threadpoolctl import threadpool_limits


# Lower endpoints of remaining-time intervals, in GPS ticks. The last is open.
STARTS = np.array([0, 1, 2, 4, 6, 9, 13, 18, 24, 32, 42, 55, 72, 96, 128,
                   175, 240, 330, 470, 680, 1000, 1500, 2300, 3500])
CENTER = np.array([-8.6108, 41.1496])
KM_PER_DEGREE = np.array([84.0, 111.0])
GEO_CENTERS = np.array([(x, y) for x in (-7, -3.5, 0, 3.5, 7)
                        for y in (-3, 0, 3, 6, 9)], dtype=np.float32)
GRID_STEP = 0.25
GRID_RADIUS = 128
GRID_SIZE = 2 * GRID_RADIUS + 1
MAP_FOLDS = 4
AGE_CUTS = np.array([12, 48])


def fit_completion_maps(frame):
    """Estimate local completion rates and duration tendencies with trip-level cross-fitting."""
    grid_shape = (len(AGE_CUTS) + 1, GRID_SIZE, GRID_SIZE)
    totals = np.zeros((MAP_FOLDS, 3, *grid_shape), dtype=np.float64)
    departure_shape = (3, GRID_SIZE, GRID_SIZE)
    departures = np.zeros((MAP_FOLDS, 2, *departure_shape), dtype=np.float64)
    rng = np.random.default_rng(741)
    stage_starts = np.r_[0, AGE_CUTS]
    bins = int(np.prod(grid_shape))
    for start in range(0, len(frame), 4096):
        batch = frame.iloc[start:start + 4096]
        calls = pd.Categorical(batch["CALL_TYPE"], categories=["A", "B", "C"]).codes
        for offset in range(MAP_FOLDS):
            trips = batch["POLYLINE"].to_numpy()[offset::MAP_FOLDS]
            sizes = np.fromiter(map(len, trips), dtype=np.int64, count=len(trips))
            duration = np.rint(batch["TRAVEL_TIME"].to_numpy()[offset::MAP_FOLDS] / 15)
            valid = (sizes > 1) & (sizes - 1 == duration)
            trips = trips[valid]
            lengths = sizes[valid] - 1
            if len(trips) == 0:
                continue
            origin = (np.stack([trip[0] for trip in trips]) - CENTER) * (KM_PER_DEGREE / GRID_STEP)
            known_origin = np.isfinite(origin).all(axis=1) & (np.abs(origin) <= GRID_RADIUS).all(axis=1)
            origin_cells = np.rint(origin[known_origin] + GRID_RADIUS).astype(np.int64)
            dispatch = calls[offset::MAP_FOLDS][valid][known_origin]
            known_call = dispatch >= 0
            east, north = origin_cells[known_call].T
            origin_indices = (dispatch[known_call].astype(np.int64) * GRID_SIZE + east) * GRID_SIZE + north
            departure_bins = int(np.prod(departure_shape))
            departures[offset, 0] += np.bincount(origin_indices, minlength=departure_bins).reshape(departure_shape)
            departures[offset, 1] += np.bincount(
                origin_indices, weights=np.log1p(lengths[known_origin][known_call]), minlength=departure_bins,
            ).reshape(departure_shape)
            stage_ends = np.minimum(lengths[:, None], np.column_stack([
                np.broadcast_to(AGE_CUTS, (len(trips), len(AGE_CUTS))), lengths,
            ]))
            exposure_weight = np.maximum(stage_ends - stage_starts, 0)
            sampled = np.minimum(lengths[:, None], 1 + stage_starts + (
                rng.random(exposure_weight.shape) * exposure_weight
            ).astype(np.int64))
            ticks = np.column_stack([lengths, sampled])
            coordinates = np.stack([trip[ages] for trip, ages in zip(trips, ticks)])
            cells = (coordinates - CENTER) * (KM_PER_DEGREE / GRID_STEP) + GRID_RADIUS
            inside = np.isfinite(cells).all(axis=2) & (np.abs(cells - GRID_RADIUS) <= GRID_RADIUS).all(axis=2)
            cells = np.rint(np.where(inside[:, :, None], cells, 0)).astype(np.int64)
            stages = np.searchsorted(AGE_CUTS, ticks, side="left")
            indices = (stages * GRID_SIZE + cells[:, :, 0]) * GRID_SIZE + cells[:, :, 1]
            totals[offset, 0] += np.bincount(indices[:, 0], weights=inside[:, 0],
                                             minlength=bins).reshape(grid_shape)
            exposure_weight = inside[:, 1:] * exposure_weight
            exposure_cells = indices[:, 1:].ravel()
            totals[offset, 1] += np.bincount(exposure_cells, weights=exposure_weight.ravel(),
                                             minlength=bins).reshape(grid_shape)
            # Express total duration relative to an age-dependent reference so a
            # cell with older prefixes does not automatically look longer.
            log_duration = np.log((lengths[:, None] + 1 / 15) / (sampled + 40))
            totals[offset, 2] += np.bincount(exposure_cells, weights=(exposure_weight * log_duration).ravel(),
                                             minlength=bins).reshape(grid_shape)

    def smooth(counts, prior):
        completions, exposure, duration_sum = counts
        overall = (completions.sum() + 1) / (exposure.sum() + 50)
        stage_mean = duration_sum.sum(axis=(1, 2)) / (exposure.sum(axis=(1, 2)) + 1)
        centered_duration = duration_sum - exposure * stage_mean[:, None, None]
        maps = []
        duration_maps = []
        for sigma in (1.25, 4.0):
            events = gaussian_filter(completions, (0, sigma, sigma))
            risk = gaussian_filter(exposure, (0, sigma, sigma))
            pooled_rate = (events.sum(axis=0) / overall + prior) / (risk.sum(axis=0) + prior)
            stage_rate = (completions.sum(axis=(1, 2)) + 1) / (exposure.sum(axis=(1, 2)) + 50)
            relative_rate = (events / stage_rate[:, None, None] + prior * pooled_rate) / (risk + prior)
            maps.extend([np.broadcast_to(np.log(pooled_rate), events.shape), np.log(relative_rate / pooled_rate)])
            duration_signal = gaussian_filter(centered_duration, (0, sigma, sigma))
            pooled_duration = duration_signal.sum(axis=0) / (risk.sum(axis=0) + prior)
            local_duration = (duration_signal + prior * pooled_duration) / (risk + prior)
            duration_maps.append(local_duration)
        return np.stack(maps + duration_maps).astype(np.float32)

    def smooth_departures(counts, prior):
        trips, durations = counts
        dispatch_mean = durations.sum(axis=(1, 2)) / (trips.sum(axis=(1, 2)) + 1)
        signal = gaussian_filter(durations - trips * dispatch_mean[:, None, None], (0, 2.5, 2.5))
        support = gaussian_filter(trips, (0, 2.5, 2.5))
        pooled_mean = signal.sum(axis=0) / (support.sum(axis=0) + prior)
        dispatch_effect = (signal - support * pooled_mean) / (support + prior)
        return np.concatenate([pooled_mean[None, :, :], dispatch_effect]).astype(np.float32)

    pooled = totals.sum(axis=0)
    pooled_departures = departures.sum(axis=0)
    # Keep the shrinkage proportional to the reference-set size across map folds.
    held_out_maps = (np.stack([smooth(pooled - held_out, 45) for held_out in totals]),
                     np.stack([smooth_departures(pooled_departures - held_out, 6) for held_out in departures]))
    prediction_maps = (smooth(pooled, 60), smooth_departures(pooled_departures, 8))
    return held_out_maps, prediction_maps


def completion_features(current, age, geography, fold_ids):
    # Blend the stages around the histogram boundaries when evaluating the basis.
    stage = np.interp(age, [9, 15, 40, 56], [0, 1, 1, 2])
    coordinates = np.vstack([stage, (current / GRID_STEP + GRID_RADIUS).T])

    def interpolate(maps, points):
        return np.column_stack([map_coordinates(grid, points, order=1, mode="constant") for grid in maps])

    if fold_ids is None:
        return interpolate(geography, coordinates)
    features = np.empty((len(current), geography.shape[1]), dtype=np.float32)
    for fold, maps in enumerate(geography):
        mask = fold_ids == fold
        features[mask] = interpolate(maps, coordinates[:, mask])
    return features


def departure_features(origin, call, maps, fold_ids):
    coordinates = (origin / GRID_STEP + GRID_RADIUS).T

    def interpolate(grids, points, dispatch):
        local = np.column_stack([map_coordinates(grid, points, order=1, mode="constant") for grid in grids])
        return np.column_stack([local[:, 0], np.sum(local[:, 1:] * dispatch, axis=1)])

    if fold_ids is None:
        return interpolate(maps, coordinates, call)
    features = np.empty((len(origin), 2), dtype=np.float32)
    for fold, grids in enumerate(maps):
        mask = fold_ids == fold
        features[mask] = interpolate(grids, coordinates[:, mask], call[mask])
    return features


def ramps(values, knots):
    """Bounded piecewise linear basis with one increment per knot interval."""
    knots = np.asarray(knots, dtype=np.float32)
    return np.clip((values[:, None] - knots[:-1]) / np.diff(knots), 0, 1)


def geographic_basis(points):
    radius = np.hypot(points[:, 0], points[:, 1])
    squared = np.square(points[:, None, :] - GEO_CENTERS).sum(axis=2)
    return np.column_stack([
        np.exp(-squared / (2 * 2.15**2)),
        ramps(np.log1p(radius), [0, 1, 1.7, 2.3, 3, 4.5]),
        np.clip(points / 12, -2, 2),
    ])


def batch_features(frame, polylines, sizes, ages, geography, fold_ids=None):
    """Return one design row per supplied observation age, using only its prefix."""
    rows, draws = ages.shape
    age = ages.ravel()
    offsets = np.cumsum(sizes) - sizes
    starts = np.repeat(offsets, draws)
    has_gps = np.repeat(sizes > 0, draws)
    # A dummy row also permits empty polylines at the end of this batch.
    points = (np.concatenate([*polylines, CENTER[None, :]]) - CENTER) * KM_PER_DEGREE
    points = np.clip(np.nan_to_num(points, nan=0.0, posinf=0.0, neginf=0.0), -200, 200).astype(np.float32)
    starts = np.where(has_gps, starts, len(points) - 1)
    ends = starts + age
    origin, current = points[starts], points[ends]
    recent = points[starts[:, None] + np.maximum(age[:, None] - np.arange(8, -1, -1), 0)]

    # Prefix statistics are differences of cumulative sums at the observed endpoints.
    # Resetting the cross-trip steps keeps the sums well scaled and isolates trips.
    tick = np.arange(len(points))
    steps = np.hypot(*np.diff(points, axis=0, prepend=points[:1]).T)
    steps[offsets[sizes > 0]] = 0
    steps[-1] = 0
    distance_sum = np.cumsum(np.minimum(steps, 0.9), dtype=np.float64)
    stopped_sum = np.cumsum(steps < 0.012)
    fast_sum = np.cumsum((steps >= 0.25) & (steps <= 0.9))
    moving_at = np.maximum.accumulate(np.where(steps >= 0.012, tick, 0))
    step_count = np.maximum(age, 1)
    path_length = distance_sum[ends] - distance_sum[starts]
    path_speed = path_length / step_count
    stopped_share = (stopped_sum[ends] - stopped_sum[starts]) / step_count
    fast_share = (fast_sum[ends] - fast_sum[starts]) / step_count
    trailing_stop = ends - np.maximum(starts, moving_at[ends])
    recent_steps = np.linalg.norm(np.diff(recent, axis=1), axis=2)
    recent_count = np.minimum(age, 8)
    active = age[:, None] >= np.arange(8, 0, -1)
    recent_speed = np.minimum(recent_steps, 0.65).sum(axis=1) / np.maximum(recent_count, 1)
    stopped = ((recent_steps < 0.012) & active).sum(axis=1) / np.maximum(recent_count, 1)
    last_speed = recent_steps[:, -1]
    net = current - origin
    net_distance = np.linalg.norm(net, axis=1)
    course = np.diff(recent[:, [0, 4, 8]], axis=1)
    turning = np.sum(course[:, 0] * course[:, 1], axis=1) / (
        0.02 + np.linalg.norm(course[:, 0], axis=1) * np.linalg.norm(course[:, 1], axis=1)
    )
    movement = np.minimum(age / 4, 1)
    directness = np.minimum(net_distance / np.maximum(path_length, 0.04), 1) * movement
    origin_radius = np.linalg.norm(origin, axis=1)
    current_radius = np.linalg.norm(current, axis=1)
    recent_radial_change = current_radius - np.linalg.norm(recent[:, 0], axis=1)
    path_basis = np.column_stack([
        ramps(np.log1p(path_length), [0, 0.2, 0.6, 1.2, 1.8, 2.5, 3.3, 4.4]),
        ramps(path_speed, [0, 0.035, 0.10, 0.20, 0.33, 0.5, 0.75]),
        ramps(stopped_share, [0, 0.15, 0.45, 0.75, 1]),
        ramps(fast_share, [0, 0.12, 0.35, 0.65, 1]),
        ramps(trailing_stop, [0, 1, 3, 8, 20, 60]),
        ramps(directness, [0, 0.35, 0.7, 0.9, 1]),
        np.clip((recent_speed - path_speed) / 0.22, -2, 2) * movement,
        np.clip(recent_radial_change / 1.2, -2, 2),
        np.clip((current_radius - origin_radius) / 6, -2, 2),
    ])
    motion = np.column_stack([
        ramps(recent_speed, [0, 0.025, 0.08, 0.17, 0.35, 0.65]),
        ramps(last_speed, [0, 0.02, 0.075, 0.18, 0.4, 0.65]),
        stopped,
        turning,
        ramps(np.log1p(net_distance), [0, 0.3, 0.8, 1.4, 2, 2.7, 4]),
        ramps(net_distance / np.maximum(age, 1), [0, 0.04, 0.10, 0.22, 0.45, 0.65]),
        np.clip(net / 8, -2, 2),
    ])

    depart_ts = frame["TIMESTAMP"].to_numpy()
    observed_ts = np.repeat(depart_ts, draws) + 15 * age
    local = pd.to_datetime(observed_ts, unit="s", utc=True).tz_convert("Europe/Lisbon")
    hour = local.hour.to_numpy() + local.minute.to_numpy() / 60
    phase = hour * (2 * np.pi / 24)
    weekday = local.dayofweek.to_numpy()
    week_phase = (weekday + hour / 24) * (2 * np.pi / 7)
    seasonal_phase = local.dayofyear.to_numpy() * (2 * np.pi / 365.25)
    clock = np.column_stack([np.sin(phase), np.cos(phase), np.sin(2 * phase), np.cos(2 * phase)])
    weekend = weekday >= 5
    time = np.column_stack([clock, np.sin(week_phase), np.cos(week_phase),
                            weekend, weekend[:, None] * clock, np.sin(seasonal_phase),
                            np.cos(seasonal_phase)])

    call_type = np.asarray(frame["CALL_TYPE"].fillna(""))
    call = np.repeat(call_type[:, None] == np.array(["A", "B", "C"]), draws, axis=0)
    stand = frame["ORIGIN_STAND"].fillna(0).to_numpy(dtype=np.int64)
    stand = np.repeat(np.clip(stand, 0, 63), draws)
    stand_basis = stand[:, None] == np.arange(1, 64)
    zero = age == 0
    age_basis = ramps(np.log1p(age / 4), [0, 0.4, 0.9, 1.5, 2.1, 2.8, 3.5, 4.3, 5.3, 7])
    origin_geo = geographic_basis(origin)
    current_geo = geographic_basis(current)
    early = 1 - age_basis[:, 3]
    # Smooth interactions let the same movement imply different completion rates
    # across trip stages and between the city center and outlying areas.
    outskirts = np.clip((current_radius - 2) / 6, 0, 1)
    trip_stage = np.column_stack([early * movement, age_basis[:, 4], outskirts])
    motion_context = np.column_stack([
        np.clip(recent_speed / 0.3, 0, 2), fast_share, stopped_share,
        directness, np.clip(recent_radial_change / 1.2, -2, 2),
        np.clip(np.log1p(path_length) / 2.5, 0, 2),
    ])
    context = (trip_stage[:, :, None] * motion_context[:, None, :]).reshape(len(age), -1)

    # Pool the effect of headings and motion states across overlapping regions.
    # A short or stationary displacement contributes little directional evidence.
    recent_displacement = current - recent[:, 0]
    heading = recent_displacement / (0.15 + np.linalg.norm(recent_displacement, axis=1, keepdims=True))
    local_motion = np.column_stack([
        heading,
        np.clip(recent_speed / 0.35, 0, 1.5),
        (recent_count / 8) * stopped,
    ]).astype(np.float32)
    n_regions = len(GEO_CENTERS)
    local_route = (current_geo[:, :n_regions, None] * local_motion[:, None, :]).reshape(len(age), -1)
    dispatch_origin = origin_geo[:, :n_regions] * call[:, :1]
    current_maps, origin_maps = geography
    local_maps = completion_features(current, age, current_maps, fold_ids) * has_gps[:, None]
    completion = local_maps[:, :4]
    duration_context = local_maps[:, 4:]
    departure_context = departure_features(origin, call, origin_maps, fold_ids) * has_gps[:, None]
    departure_context *= (1 / (1 + age[:, None] / 18)).astype(np.float32)
    return np.column_stack([
        age_basis, zero, ~has_gps, call, stand_basis,
        (call[:, :, None] * np.column_stack([zero, age_basis[:, 2:6]])[:, None, :]).reshape(rows * draws, -1),
        time, call * clock[:, 1, None], call * weekend[:, None], origin_geo, current_geo,
        motion, early[:, None] * motion, zero[:, None] * origin_geo[:, :len(GEO_CENTERS)],
        path_basis, context, local_route, dispatch_origin,
        completion, early[:, None] * completion, (movement * stopped)[:, None] * completion,
        duration_context, early[:, None] * duration_context, departure_context,
    ]).astype(np.float32)


def training_batches(frame, draws, geography):
    rng = np.random.default_rng(184)
    for start in range(0, len(frame), 4096):
        batch = frame.iloc[start:start + 4096]
        polylines = batch["POLYLINE"].to_numpy()
        sizes = np.fromiter(map(len, polylines), dtype=np.int64, count=len(batch))
        duration = np.maximum(np.rint(batch["TRAVEL_TIME"].to_numpy() / 15).astype(np.int64), 0)
        last = np.minimum(np.maximum(sizes - 1, 0), duration)
        fractions = (np.arange(draws) + rng.random((len(batch), draws))) / draws
        positive = np.minimum(1 + (last[:, None] * fractions).astype(np.int64), last[:, None])
        ages = np.column_stack([np.zeros(len(batch), dtype=np.int64), positive])
        # Enumerate age zero and stratify the positive ages. Each possible positive
        # tick has unit expected weight. Give age zero extra weight as its own regime.
        weights = np.empty_like(ages, dtype=np.float32)
        weights[:, 0] = 4
        weights[:, 1:] = last[:, None] / draws
        keep = weights.ravel() > 0
        fold_ids = np.repeat(np.arange(start, start + len(batch)) % MAP_FOLDS, 1 + draws)
        yield (batch_features(batch, polylines, sizes, ages, geography, fold_ids)[keep],
               (duration[:, None] - ages).ravel()[keep], weights.ravel()[keep])


def fit_hazard(features, events, weights, device, iterations):
    # Separate baseline logits account for interval widths. Smooth horizon-varying
    # covariate effects share coefficients across intervals, with an extra effect at zero.
    horizon = np.log1p(STARTS[:-1] / 4)
    horizon_basis = np.column_stack([
        np.ones(len(horizon)),
        ramps(horizon, [0, 0.8, 1.8, 2.8, 4.0, 5.5, 6.5]),
        STARTS[:-1] == 0,
    ])
    basis = torch.as_tensor(horizon_basis, dtype=torch.float32, device=device)
    outcomes = np.bincount(events, weights=weights, minlength=len(STARTS))
    risk = np.cumsum(outcomes[::-1])[::-1]
    initial = np.log((outcomes[:-1] + 0.5) / (risk[1:] + 0.5))
    baseline = torch.nn.Parameter(torch.as_tensor(initial, dtype=torch.float32, device=device))
    coefficients = torch.nn.Parameter(torch.zeros((features.shape[1], basis.shape[1]), device=device))
    intervals = torch.arange(len(STARTS) - 1, device=device)
    regularization = torch.tensor([1, 2, 2, 2, 2, 3, 4, 1], dtype=torch.float32, device=device)
    optimizer = torch.optim.LBFGS([coefficients, baseline], max_iter=iterations,
                                  history_size=12, line_search_fn="strong_wolfe",
                                  tolerance_grad=2e-6, tolerance_change=1e-8)
    total_weight = float(weights.sum(dtype=np.float64))
    x = torch.from_numpy(features).to(device)
    event_ids = torch.as_tensor(events, device=device)
    weight = torch.as_tensor(weights, device=device) / total_weight
    batch_size = 32768

    def closure():
        optimizer.zero_grad()
        penalty = 0.00022 * (coefficients.square() * regularization).sum()
        penalty.backward()
        loss = penalty.detach()
        for start in range(0, len(x), batch_size):
            chunk = slice(start, start + batch_size)
            event = event_ids[chunk, None]
            logits = (x[chunk] @ coefficients) @ basis.T + baseline
            signed = torch.where(intervals == event, -logits, logits)
            log_likelihood = torch.nn.functional.softplus(signed) * (intervals <= event)
            batch_loss = (log_likelihood.sum(dim=1) * weight[chunk]).sum()
            batch_loss.backward()
            loss = loss + batch_loss.detach()
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        return (coefficients @ basis.T).cpu().numpy(), baseline.cpu().numpy()


def fit_and_predict(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Fit on historical trips and predict the conditional RMSLE-optimal duration."""
    threads = max(1, int(os.environ.get("AUTORESEARCH_NUM_THREADS", "4")))
    torch.set_num_threads(threads)
    device = torch.device("cuda" if len(train_df) >= 100_000 and torch.cuda.is_available() else "cpu")
    if device.type == "cpu" and len(train_df) > 260_000:
        train_df = train_df.sample(n=260_000, random_state=184)
    geography, prediction_geography = fit_completion_maps(train_df)
    draws = 4 if len(train_df) < 60_000 else 1
    # Preallocate at the maximum number of retained prefixes to keep memory bounded.
    capacity = len(train_df) * (1 + draws)
    cursor = 0
    for matrix, remaining, weight in training_batches(train_df, draws, geography):
        if cursor == 0:
            features = np.empty((capacity, matrix.shape[1]), dtype=np.float32)
            durations = np.empty(capacity, dtype=np.int64)
            weights = np.empty(capacity, dtype=np.float32)
        end = cursor + len(matrix)
        features[cursor:end], durations[cursor:end], weights[cursor:end] = matrix, remaining, weight
        cursor = end
    durations = durations[:cursor]
    weights = weights[:cursor]
    events = np.searchsorted(STARTS[1:], durations, side="right")

    counts = np.bincount(events, weights=weights, minlength=len(STARTS))
    sums = np.bincount(events, weights=weights * np.log1p(durations), minlength=len(STARTS))
    midpoints = np.r_[(STARTS[:-1] + STARTS[1:] - 1) / 2, STARTS[-1] * 1.3]
    representative = np.maximum(STARTS, np.expm1(np.divide(
        sums, counts, out=np.log1p(midpoints), where=counts > 0,
    )))
    with threadpool_limits(limits=threads):
        coefficients, baseline = fit_hazard(features[:cursor], events, weights, device, iterations=72)
    del features
    if device.type == "cuda":
        torch.cuda.empty_cache()

    def predict(frame):
        estimates = np.empty(len(frame), dtype=np.float64)
        for start in range(0, len(frame), 4096):
            batch = frame.iloc[start:start + 4096]
            polylines = batch["POLYLINE"].to_numpy()
            sizes = np.fromiter(map(len, polylines), dtype=np.int64, count=len(batch))
            age = np.maximum(0, sizes - 1)
            matrix = batch_features(batch, polylines, sizes, age[:, None], prediction_geography)
            logits = matrix @ coefficients + baseline
            # Force completion in the open final interval and integrate log total time.
            hazard = 1 / (1 + np.exp(-np.clip(logits.astype(np.float64), -40, 40)))
            survival = np.column_stack([np.ones(len(batch)), np.cumprod(1 - hazard, axis=1)])
            masses = np.column_stack([survival[:, :-1] * hazard, survival[:, -1]])
            log_total = np.log1p(15 * (age[:, None] + representative))
            prediction = np.expm1((masses * log_total).sum(axis=1))
            estimates[start:start + len(batch)] = np.maximum(age * 15, prediction)
        return estimates

    return predict(val_df), predict(test_df) if test_df is not None else None
