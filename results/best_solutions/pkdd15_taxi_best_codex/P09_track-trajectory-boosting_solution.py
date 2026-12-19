"""Predict snapshot trip duration from pickup context and visible GPS motion."""

import os

import lightgbm as lgb
import numpy as np
import pandas as pd


# The longitude scale is evaluated at Porto's latitude. Distances are in metres.
LON_SCALE = 111_320 * np.cos(np.deg2rad(41.15))
LAT_SCALE = 111_132
STOP_DISTANCE = 12.0
MOTION_FEATURES = 31
CATEGORICAL_COLUMNS = [0, 1, 2, 3]
PICKUP_CELL_SIZE = 1_000
PICKUP_GRID_WIDTH = 64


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


def pickup_points(routes: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    starts = np.full((len(lengths), 2), np.nan, dtype=np.float32)
    present = lengths > 0
    starts[present] = np.asarray([route[0] for route in routes[present]]).reshape(-1, 2)
    starts[~np.isfinite(starts)] = np.nan
    return starts


def pickup_groups(call_type: np.ndarray, starts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Group pickups by call type and by call type within kilometre cells."""
    call_group = np.where(np.isfinite(call_type), call_type + 1, 0).astype(np.int32)
    offset = (starts - [-8.6108, 41.1496]) * [LON_SCALE, LAT_SCALE]
    cells = np.floor(offset / PICKUP_CELL_SIZE) + PICKUP_GRID_WIDTH // 2
    inside = ((cells >= 0) & (cells < PICKUP_GRID_WIDTH)).all(axis=1) & (call_group > 0)
    east, north = cells[inside].astype(np.int32).T
    local_group = np.zeros(len(starts), dtype=np.int32)
    local_group[inside] = (east + north * PICKUP_GRID_WIDTH) * 3 + call_group[inside]
    return call_group, local_group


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
        center = np.hypot((points[last, 0] + 8.6108) * LON_SCALE, (points[last, 1] - 41.1496) * LAT_SCALE)
        result[batch] = np.column_stack([
            steps, points[begin], points[last], displacement, direct, travelled,
            direct / np.maximum(travelled, 1), speed, fastest_step, stops / safe_valid_steps,
            stop_streak, valid_steps == 0, valid_steps / steps,
            early_speed, recent_speed, medium_speed, recent_speed - early_speed,
            recent_stops, medium_stops, recent_displacement, recent_direct,
            recent_displacement / np.maximum(recent_direct[:, None], 1), center,
            points[recent_begin], np.where(valid[last], distance[last] / 15, np.nan),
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


class GroupedDurations:
    """Look up totals of training routes long enough for a given prefix."""

    def __init__(self, groups: np.ndarray, lengths: np.ndarray, labels: np.ndarray, stride: int):
        self.stride = stride
        known = groups > 0
        keys = groups[known].astype(np.int64) * stride + lengths[known]
        order = np.argsort(keys)
        self.keys = keys[order]
        self.label_sum = np.concatenate([[0.0], np.cumsum(labels[known][order])])
        boundaries = np.arange(int(groups.max()) + 2, dtype=np.int64) * stride
        self.group_end = np.searchsorted(self.keys, boundaries[1:])

    def totals(self, groups: np.ndarray, ages: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        keys = groups.astype(np.int64) * self.stride + np.minimum(ages, self.stride - 1)
        first = np.searchsorted(self.keys, keys)
        last = self.group_end[np.minimum(groups, len(self.group_end) - 1)]
        # For a group beyond the final stored group, both indices equal the table size.
        return last - first, self.label_sum[last] - self.label_sum[first]


class PickupAgeBaseline:
    def __init__(
        self, lengths: np.ndarray, labels: np.ndarray, call_group: np.ndarray, local_group: np.ndarray,
    ):
        stride = int(lengths.max()) + 2
        self.counts = np.cumsum(np.bincount(lengths, minlength=stride)[::-1])[::-1]
        self.sums = np.cumsum(np.bincount(lengths, weights=labels, minlength=stride)[::-1])[::-1]
        self.by_call = GroupedDurations(call_group, lengths, labels, stride)
        self.by_cell = GroupedDurations(local_group, lengths, labels, stride)

    def predict(
        self, ages: np.ndarray, call_group: np.ndarray, local_group: np.ndarray,
        own_label: np.ndarray | None = None,
    ) -> np.ndarray:
        log_elapsed = np.log1p(np.maximum(0, ages - 1) * 15)
        index = np.minimum(ages, len(self.counts) - 1)
        counts, sums = self.counts[index], self.sums[index]
        if own_label is not None:
            counts -= 1
            sums -= own_label
        baseline = np.divide(sums, counts, out=log_elapsed.copy(), where=counts > 0)
        for groups, table, prior_count in (
            (call_group, self.by_call, 256), (local_group, self.by_cell, 128),
        ):
            counts, sums = table.totals(groups, ages)
            if own_label is not None:
                counts -= groups > 0
                sums -= np.where(groups > 0, own_label, 0.0)
            baseline = (sums + prior_count * baseline) / (counts + prior_count)
        return np.maximum(baseline, log_elapsed)


def fit_and_predict(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Fit two log-duration models and return floor-constrained seconds."""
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
    starts = pickup_points(routes, lengths)
    pickup = fit_model(
        np.column_stack([metadata[pickup_rows], starts[pickup_rows]]),
        labels[pickup_rows], None, threads, motion=False,
    )

    # Every eligible age contributes one unit of discrete snapshot exposure.
    # Stratify early ages to retain examples even when the trip is very long.
    early_eligible = np.flatnonzero(lengths > 1)
    late_eligible = np.flatnonzero(lengths > 10)
    motion = None
    if len(early_eligible):
        call_group, local_group = pickup_groups(metadata[:, 0], starts)
        baseline = PickupAgeBaseline(lengths, labels, call_group, local_group)
        early_trips = sample_rows(early_eligible, 400_000, rng)
        later_trips = sample_rows(late_eligible, 800_000, rng)
        early_count = np.minimum(lengths[early_trips], 10) - 1
        late_count = lengths[later_trips] - 10
        # Correct for both stratified route subsampling and repeated age draws.
        late_draws = 3 if len(early_eligible) < 50_000 else 1
        early_weights = early_count * (len(early_eligible) / len(early_trips))
        late_weights = late_count * (len(late_eligible) / max(1, len(later_trips)) / late_draws)
        train_rows = np.concatenate([early_trips, *([later_trips] * late_draws)])
        prefix_lengths = np.concatenate([
            rng.integers(2, early_count + 2),
            *(rng.integers(11, lengths[later_trips] + 1) for _ in range(late_draws)),
        ])
        weights = np.concatenate([early_weights, *([late_weights] * late_draws)])
        features = np.empty((len(train_rows), metadata.shape[1] + MOTION_FEATURES), dtype=np.float32)
        for start in range(0, len(train_rows), 65_536):
            batch = slice(start, start + 65_536)
            rows = train_rows[batch]
            features[batch, :metadata.shape[1]] = metadata[rows]
            features[batch, metadata.shape[1]:] = motion_features(routes[rows], prefix_lengths[batch])
        route_labels = labels[train_rows]
        residuals = route_labels - baseline.predict(
            prefix_lengths, call_group[train_rows], local_group[train_rows], own_label=route_labels,
        )
        motion = fit_model(features, residuals, weights / weights.mean(), threads, motion=True)
        del features

    def predict(frame: pd.DataFrame) -> np.ndarray:
        routes = frame['POLYLINE'].to_numpy()
        lengths = np.fromiter(map(len, routes), dtype=np.int32, count=len(routes))
        metadata = context(frame, caller_counts, caller_codes, taxi_codes)
        starts = pickup_points(routes, lengths)
        logged = np.empty(len(frame), dtype=np.float64)
        has_motion = (lengths > 1) & (motion is not None)
        if (~has_motion).any():
            logged[~has_motion] = pickup.predict(
                np.column_stack([metadata[~has_motion], starts[~has_motion]]),
                num_threads=threads,
            )
        if has_motion.any():
            features = np.column_stack([
                metadata[has_motion], motion_features(routes[has_motion], lengths[has_motion]),
            ])
            call_group, local_group = pickup_groups(metadata[has_motion, 0], starts[has_motion])
            logged[has_motion] = baseline.predict(lengths[has_motion], call_group, local_group)
            logged[has_motion] += motion.predict(features, num_threads=threads)
        elapsed = np.maximum(0, lengths - 1) * 15
        return np.maximum(elapsed, np.expm1(logged))

    return predict(val_df), predict(test_df) if test_df is not None else None
