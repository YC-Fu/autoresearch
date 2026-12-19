"""Predict snapshot trip duration from pickup context and visible GPS motion."""

import os

import lightgbm as lgb
import numpy as np
import pandas as pd


# The longitude scale is evaluated at Porto's latitude. Distances are in metres.
LON_SCALE = 111_320 * np.cos(np.deg2rad(41.15))
LAT_SCALE = 111_132
STOP_DISTANCE = 12.0
REPEATED_FIX_DISTANCE = 1.0
MAX_PLAUSIBLE_STEP = 45.0 * 15
MOTION_FEATURES = 51
CATEGORICAL_COLUMNS = [0, 1, 2, 3]


def context(
    frame: pd.DataFrame, caller_counts: pd.Series, caller_codes: pd.Series, taxi_codes: pd.Series,
) -> np.ndarray:
    call_type = frame['CALL_TYPE'].map({'A': 0, 'B': 1, 'C': 2})
    stand = frame['ORIGIN_STAND'].where(call_type.eq(1))
    caller = frame['ORIGIN_CALL'].where(call_type.eq(0))
    frequency = caller.map(caller_counts)
    # A missing caller, a known sparse caller, and a non-phone pickup have
    # different semantics. Call type and frequency carry that distinction.
    repeat_caller = caller.map(caller_codes).fillna(0).where(caller.notna())
    local_time = pd.to_datetime(frame['TIMESTAMP'], unit='s', utc=True).dt.tz_convert('Europe/Lisbon')
    hour = local_time.dt.hour.to_numpy() + local_time.dt.minute.to_numpy() / 60
    weekday = local_time.dt.dayofweek.to_numpy()
    hour_angle = hour * (2 * np.pi / 24)
    week_angle = weekday * (2 * np.pi / 7)
    year_angle = (local_time.dt.dayofyear.to_numpy() - 1) * (2 * np.pi / 365.25)
    weekday_hour = (weekday * 24 + hour) * (2 * np.pi / 168)
    return np.column_stack([
        call_type, stand, repeat_caller, frame['TAXI_ID'].map(taxi_codes), np.log1p(frequency.fillna(0)),
        frame['MISSING_DATA'], hour, np.sin(hour_angle), np.cos(hour_angle), weekday,
        weekday >= 5, np.sin(week_angle), np.cos(week_angle),
        np.sin(weekday_hour), np.cos(weekday_hour), np.sin(year_angle), np.cos(year_angle),
    ]).astype(np.float32)


def pickup_features(metadata: np.ndarray, routes: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    starts = np.full((len(lengths), 2), np.nan, dtype=np.float32)
    present = lengths > 0
    starts[present] = np.asarray([route[0] for route in routes[present]]).reshape(-1, 2)
    starts[~np.isfinite(starts)] = np.nan
    return np.column_stack([metadata, starts])


def motion_features(routes: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """Summarize batches of prefixes of at least two points."""
    result = np.empty((len(lengths), MOTION_FEATURES), dtype=np.float32)
    for start in range(0, len(lengths), 4096):
        batch = slice(start, start + 4096)
        size = lengths[batch]
        end = np.cumsum(size)
        begin = end - size
        last = end - 1
        steps = size - 1
        points = np.concatenate([route[:n] for route, n in zip(routes[batch], size, strict=True)])
        points = points.astype(np.float64, copy=False)
        points[~np.isfinite(points)] = np.nan
        east = np.diff(points[:, 0], prepend=np.nan) * LON_SCALE
        north = np.diff(points[:, 1], prepend=np.nan) * LAT_SCALE
        distance = np.hypot(east, north)
        valid = np.isfinite(distance)
        valid[begin] = False
        distance[~valid] = 0.0
        stopped = valid & (distance <= STOP_DISTANCE)
        moving = valid & ~stopped
        path_sum = np.cumsum(distance)
        stop_sum = np.cumsum(stopped)
        valid_sum = np.cumsum(valid)
        travelled = path_sum[last] - path_sum[begin]
        valid_steps = valid_sum[last] - valid_sum[begin]
        stops = stop_sum[last] - stop_sum[begin]
        displacement = (points[last] - points[begin]) * [LON_SCALE, LAT_SCALE]
        direct = np.hypot(displacement[:, 0], displacement[:, 1])
        safe_valid_steps = np.where(valid_steps > 0, valid_steps, np.nan)
        speed = travelled / (15 * safe_valid_steps)
        fastest_step = np.maximum.reduceat(distance, begin) / 15
        # The last moving step in each prefix gives the current stop length.
        index = np.arange(len(points))
        last_move = np.maximum.accumulate(np.where(moving, index, -1))[last]
        stop_streak = last - np.maximum(last_move, begin)
        stop_streak = np.where(valid_steps == steps, stop_streak, np.nan)

        early_end = begin + np.minimum(steps, 4)
        recent_begin = last - np.minimum(steps, 4)
        medium_begin = last - np.minimum(steps, 12)
        early_count = valid_sum[early_end] - valid_sum[begin]
        recent_count = valid_sum[last] - valid_sum[recent_begin]
        medium_count = valid_sum[last] - valid_sum[medium_begin]
        early_speed = (path_sum[early_end] - path_sum[begin]) / (15 * np.where(early_count, early_count, np.nan))
        recent_speed = (path_sum[last] - path_sum[recent_begin]) / (15 * np.where(recent_count, recent_count, np.nan))
        medium_speed = (path_sum[last] - path_sum[medium_begin]) / (15 * np.where(medium_count, medium_count, np.nan))
        recent_stops = (stop_sum[last] - stop_sum[recent_begin]) / np.where(recent_count, recent_count, np.nan)
        medium_stops = (stop_sum[last] - stop_sum[medium_begin]) / np.where(medium_count, medium_count, np.nan)
        recent_displacement = (points[last] - points[recent_begin]) * [LON_SCALE, LAT_SCALE]
        recent_direct = np.hypot(recent_displacement[:, 0], recent_displacement[:, 1])
        repeated = valid & (distance <= REPEATED_FIX_DISTANCE)
        jumps = valid & (distance > MAX_PLAUSIBLE_STEP)
        credible_motion = moving & ~jumps
        repeat_sum = np.cumsum(repeated)
        jump_sum = np.cumsum(jumps)
        moving_sum = np.cumsum(credible_motion)
        credible_path = np.cumsum(np.where(credible_motion, distance, 0.0))
        moving_steps = moving_sum[last] - moving_sum[begin]
        moving_speed = (credible_path[last] - credible_path[begin]) / (15 * np.where(moving_steps, moving_steps, np.nan))
        recent_moving_speed = (credible_path[last] - credible_path[recent_begin]) / (15 * np.where(recent_count, recent_count, np.nan))
        recent_jumps = jump_sum[last] - jump_sum[recent_begin]
        recent_reliable = (recent_count == last - recent_begin) & (recent_jumps == 0)
        recent_path = path_sum[last] - path_sum[recent_begin]
        last_nonrepeat = np.maximum.accumulate(np.where(~repeated, index, -1))[last]
        repeat_streak = last - last_nonrepeat

        # Consecutive credible steps reveal changes of direction within the prefix.
        turn = np.zeros(len(points), dtype=bool)
        turn[1:] = credible_motion[:-1] & credible_motion[1:]
        turn_dot = east[:-1] * east[1:] + north[:-1] * north[1:]
        turn_scale = distance[:-1] * distance[1:]
        reversal = np.zeros(len(points), dtype=bool)
        reversal[1:] = turn[1:] & (turn_dot < -0.5 * turn_scale)
        turn_sum = np.cumsum(turn)
        reversal_sum = np.cumsum(reversal)
        turn_count = turn_sum[last] - turn_sum[begin]
        reversal_share = (reversal_sum[last] - reversal_sum[begin]) / np.where(turn_count, turn_count, np.nan)

        # Compare the latest six intervals with the preceding part of the last 32.
        contrast_split = np.maximum(begin, last - 6)
        contrast_begin = np.maximum(begin, last - 32)
        recent_support = (valid_sum[last] - valid_sum[contrast_split]) - (jump_sum[last] - jump_sum[contrast_split])
        earlier_support = (valid_sum[contrast_split] - valid_sum[contrast_begin]) - (
            jump_sum[contrast_split] - jump_sum[contrast_begin]
        )
        recent_denominator = np.where(recent_support, recent_support, np.nan)
        earlier_denominator = np.where(earlier_support, earlier_support, np.nan)
        plausible_path = np.cumsum(np.where(jumps, 0.0, distance))
        # P23's log pace uses eight times the mean interval distance in km.
        recent_pace = np.log1p(0.008 * (plausible_path[last] - plausible_path[contrast_split]) / recent_denominator)
        earlier_pace = np.log1p(0.008 * (plausible_path[contrast_split] - plausible_path[contrast_begin]) / earlier_denominator)
        recent_stop_share = (stop_sum[last] - stop_sum[contrast_split]) / recent_denominator
        earlier_stop_share = (stop_sum[contrast_split] - stop_sum[contrast_begin]) / earlier_denominator
        contrast_support = np.minimum(np.minimum(recent_support, earlier_support) / 6, 1)

        radial_shift = (points[contrast_begin] - points[begin]) * [LON_SCALE, LAT_SCALE]
        prior_direct = np.hypot(radial_shift[:, 0], radial_shift[:, 1])
        radial_change = np.where(recent_support + earlier_support == last - contrast_begin,
                                 np.arcsinh((direct - prior_direct) / 500), np.nan)

        turn_cosine = np.divide(turn_dot, turn_scale, out=np.ones_like(turn_dot), where=turn[1:])
        turn_size_sum = np.cumsum(np.r_[0.0, (1 - np.clip(turn_cosine, -1, 1)) / 2])
        # Skip pairs crossing either window boundary, including empty windows.
        recent_pair_start = np.minimum(contrast_split + 1, last)
        earlier_pair_start = np.minimum(contrast_begin + 1, contrast_split)
        recent_pairs = turn_sum[last] - turn_sum[recent_pair_start]
        earlier_pairs = turn_sum[contrast_split] - turn_sum[earlier_pair_start]
        recent_turn = (turn_size_sum[last] - turn_size_sum[recent_pair_start]) / (recent_pairs + 2)
        earlier_turn = (turn_size_sum[contrast_split] - turn_size_sum[earlier_pair_start]) / (earlier_pairs + 2)
        recent_turn = np.where(recent_pairs > 0, recent_turn, np.nan)
        earlier_turn = np.where(earlier_pairs > 0, earlier_turn, np.nan)

        radial_progress = np.sum(recent_displacement * displacement, axis=1) / np.maximum(direct, 1)
        center = np.hypot((points[last, 0] + 8.6108) * LON_SCALE, (points[last, 1] - 41.1496) * LAT_SCALE)
        result[batch] = np.column_stack([
            steps, points[begin], points[last], displacement, direct, travelled,
            direct / np.maximum(travelled, 1), speed, fastest_step, stops / safe_valid_steps,
            stop_streak, valid_steps == 0, valid_steps / steps,
            early_speed, recent_speed, medium_speed, recent_speed - early_speed,
            recent_stops, medium_stops, recent_displacement, recent_direct,
            recent_displacement / np.maximum(recent_direct[:, None], 1), center,
            points[recent_begin], np.where(valid[last], distance[last] / 15, np.nan),
            (repeat_sum[last] - repeat_sum[begin]) / safe_valid_steps,
            (repeat_sum[last] - repeat_sum[recent_begin]) / np.where(recent_count, recent_count, np.nan),
            repeat_streak, (jump_sum[last] - jump_sum[begin]) / safe_valid_steps,
            recent_jumps > 0, moving_speed, recent_moving_speed, moving_steps / safe_valid_steps,
            np.where(recent_reliable, recent_direct / np.maximum(recent_path, 1), np.nan),
            np.where(recent_reliable, radial_progress / (15 * (last - recent_begin)), np.nan),
            reversal_share,
            recent_pace * (recent_support / 6),
            (recent_pace - earlier_pace) * contrast_support,
            (recent_stop_share - earlier_stop_share) * contrast_support,
            recent_support, earlier_support, radial_change,
            recent_turn, earlier_turn, recent_turn - earlier_turn,
        ])
    return result


def fit_model(
    features: np.ndarray, targets: np.ndarray, weights: np.ndarray | None, threads: int, *, motion: bool,
) -> lgb.Booster:
    count = len(targets)
    full_size = count >= 300_000
    model = lgb.LGBMRegressor(
        objective='regression', learning_rate=0.055,
        n_estimators=(170 if full_size else 145) if motion else (100 if full_size else 95),
        num_leaves=(63 if full_size else 31) if motion else (31 if full_size else 15),
        min_child_samples=max(8, min(100, count // 420)),
        max_bin=63 if motion else 127, reg_lambda=3.0, cat_smooth=24, cat_l2=15,
        feature_fraction=0.85, bagging_fraction=0.8, bagging_freq=4,
        n_jobs=threads, force_col_wise=True, verbosity=-1, random_state=29,
    )
    model.fit(features, targets, sample_weight=weights, categorical_feature=CATEGORICAL_COLUMNS)
    return model.booster_


def sample_rows(rows: np.ndarray, limit: int, rng: np.random.Generator) -> np.ndarray:
    if len(rows) <= limit:
        return rows
    return np.sort(rng.choice(rows, limit, replace=False))


def exposure_overlap(survivors: np.ndarray) -> tuple[int, int]:
    """Find exposure-weighted age quantiles in 15-second steps."""
    exposure = survivors[1:]
    cumulative = np.cumsum(exposure)
    lower, upper = np.searchsorted(cumulative, cumulative[-1] * np.array([0.20, 0.45])) + 1
    if lower == upper and len(exposure) > 1:
        lower = max(1, lower - 1)
        upper = min(len(exposure), upper + 1)
    return int(lower), int(upper)


def sample_age_band(
    last_ages: np.ndarray, first: int, last: int, limit: int, draws: int, rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    eligible = np.flatnonzero(last_ages >= first) if first <= last else np.empty(0, dtype=np.intp)
    rows = sample_rows(eligible, limit, rng)
    counts = np.minimum(last_ages[rows], last) - first + 1
    # Each draw represents its eligible ages and the inverse trip inclusion probability.
    weights = counts * (len(eligible) / max(1, len(rows)) / draws)
    ages = rng.integers(first, first + counts, size=(draws, len(rows)))
    return np.tile(rows, draws), ages.ravel() + 1, np.tile(weights, draws)


def sample_established_ages(
    last_ages: np.ndarray, survivors: np.ndarray, overlap_end: int, draws: int, rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    first = overlap_end + 1
    if first >= len(survivors):
        return sample_age_band(last_ages, first, first - 1, 0, draws, rng)

    cumulative = np.cumsum(survivors[first:])
    cuts = first + 1 + np.searchsorted(cumulative, cumulative[-1] * np.array([1 / 3, 2 / 3]))
    edges = np.unique(np.r_[first, cuts, len(survivors)])
    remaining = min(560_000, max(len(edges) - 1, int(survivors[first])))
    bands = []
    # Allocate from oldest to youngest so unused capacity goes to better-supported ages.
    for index in range(len(edges) - 2, -1, -1):
        band = sample_age_band(last_ages, edges[index], edges[index + 1] - 1, remaining // (index + 1), draws, rng)
        bands.append(band)
        remaining -= len(band[0]) // draws
    rows, lengths, weights = zip(*bands, strict=True)
    return np.concatenate(rows), np.concatenate(lengths), np.concatenate(weights)


def established_baseline(
    ages: np.ndarray, survivors: np.ndarray, log_sums: np.ndarray, own_target: np.ndarray | None = None,
) -> np.ndarray:
    floor = np.log1p(ages * 15)
    supported = ages < len(survivors)
    supported_ages = ages[supported]
    count = survivors[supported_ages]
    total = log_sums[supported_ages]
    if own_target is not None:
        count = count - 1
        total = total - own_target[supported]
    # Let the floor anchor the estimate as the number of surviving routes falls.
    floor[supported] += (total - count * floor[supported]) / (count + 16)
    return floor


def fit_and_predict(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Fit pickup and overlapping motion models for log1p trip duration."""
    threads = int(os.environ.get('AUTORESEARCH_NUM_THREADS', '4'))
    rng = np.random.default_rng(29)
    caller_counts = train_df.loc[train_df['CALL_TYPE'].eq('A'), 'ORIGIN_CALL'].value_counts()
    callers = caller_counts.index[caller_counts.to_numpy() >= 16]
    caller_codes = pd.Series(np.arange(1, len(callers) + 1), index=callers)
    taxis = pd.Index(train_df['TAXI_ID'].dropna().unique())
    taxi_codes = pd.Series(np.arange(len(taxis)), index=taxis)
    metadata = context(train_df, caller_counts, caller_codes, taxi_codes)
    routes = train_df['POLYLINE'].to_numpy()
    lengths = np.fromiter(map(len, routes), dtype=np.int32, count=len(routes))
    labels = np.log1p(train_df['TRAVEL_TIME'].to_numpy(dtype=np.float64))
    pickup_rows = sample_rows(np.arange(len(routes)), 500_000, rng)
    pickup = fit_model(
        pickup_features(metadata[pickup_rows], routes[pickup_rows], lengths[pickup_rows]),
        labels[pickup_rows], None, threads, motion=False,
    )

    last_ages = np.maximum(0, lengths - 1)
    early_motion = established_motion = None
    if last_ages.any():
        survivors = np.cumsum(np.bincount(last_ages)[::-1])[::-1]
        log_sums = np.cumsum(np.bincount(last_ages, weights=labels)[::-1])[::-1]
        overlap_start, overlap_end = exposure_overlap(survivors)
        repeat_draws = 2 if np.count_nonzero(last_ages) < 50_000 else 1
        early = sample_age_band(last_ages, 1, overlap_start - 1, 360_000, 1, rng)
        overlap = sample_age_band(last_ages, overlap_start, overlap_end, 280_000, repeat_draws, rng)
        established = sample_established_ages(last_ages, survivors, overlap_end, repeat_draws, rng)
        train_rows, prefix_lengths, weights = (
            np.concatenate(bands) for bands in zip(early, overlap, established, strict=True)
        )
        features = np.empty((len(train_rows), metadata.shape[1] + MOTION_FEATURES), dtype=np.float32)
        for start in range(0, len(train_rows), 65_536):
            batch = slice(start, start + 65_536)
            rows = train_rows[batch]
            features[batch, :metadata.shape[1]] = metadata[rows]
            features[batch, metadata.shape[1]:] = motion_features(routes[rows], prefix_lengths[batch])
        targets = labels[train_rows]
        overlap_offset = len(early[0])
        early_end = overlap_offset + len(overlap[0])
        early_weights = weights[:early_end]
        established_weights = weights[overlap_offset:]
        early_motion = fit_model(
            features[:early_end], targets[:early_end], early_weights / early_weights.mean(), threads, motion=True,
        )
        established_targets = targets[overlap_offset:]
        baseline = established_baseline(prefix_lengths[overlap_offset:] - 1, survivors, log_sums, established_targets)
        established_motion = fit_model(
            features[overlap_offset:], established_targets - baseline,
            established_weights / established_weights.mean(), threads, motion=True,
        )
        del features

    def predict(frame: pd.DataFrame) -> np.ndarray:
        routes = frame['POLYLINE'].to_numpy()
        lengths = np.fromiter(map(len, routes), dtype=np.int32, count=len(routes))
        metadata = context(frame, caller_counts, caller_codes, taxi_codes)
        logged = np.empty(len(frame), dtype=np.float64)
        ages = np.maximum(0, lengths - 1)
        has_motion = (ages > 0) & (early_motion is not None)
        if (~has_motion).any():
            logged[~has_motion] = pickup.predict(
                pickup_features(metadata[~has_motion], routes[~has_motion], lengths[~has_motion]),
                num_threads=threads,
            )
        if has_motion.any():
            motion_ages = ages[has_motion]
            features = np.column_stack([
                metadata[has_motion], motion_features(routes[has_motion], lengths[has_motion]),
            ])
            fraction = np.clip((motion_ages - overlap_start) / max(1, overlap_end - overlap_start), 0, 1)
            blend = fraction**2 * (3 - 2 * fraction)
            early_rows = blend < 1
            established_rows = blend > 0
            motion_logs = np.zeros(len(motion_ages), dtype=np.float64)
            if early_rows.any():
                motion_logs[early_rows] = (1 - blend[early_rows]) * early_motion.predict(
                    features[early_rows], num_threads=threads,
                )
            if established_rows.any():
                baseline = established_baseline(motion_ages[established_rows], survivors, log_sums)
                residual = established_motion.predict(
                    features[established_rows], num_threads=threads,
                )
                motion_logs[established_rows] += blend[established_rows] * (baseline + residual)
            logged[has_motion] = motion_logs
        return np.maximum(ages * 15, np.expm1(logged))

    return predict(val_df), predict(test_df) if test_df is not None else None
