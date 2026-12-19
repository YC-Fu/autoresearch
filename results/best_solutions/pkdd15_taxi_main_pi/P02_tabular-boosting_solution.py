"""Predict log total duration from fold-local samples of in-progress taxi trips."""

import os

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from catboost.utils import get_gpu_device_count


CITY_CENTER = np.array([-8.6108, 41.1496])
KM_PER_DEGREE = np.array([83.9, 111.2])
AIRPORT = (np.array([-8.6814, 41.2481]) - CITY_CENTER) * KM_PER_DEGREE
GEOMETRY_BATCH_SIZE = 12_000


def metadata_codes(frame):
    call_type = frame["CALL_TYPE"].map({"A": 0, "B": 1, "C": 2}).fillna(3).to_numpy(dtype=np.int64)
    stand = frame["ORIGIN_STAND"].fillna(-1).to_numpy(dtype=np.int64)
    caller = frame["ORIGIN_CALL"].fillna(-1).to_numpy(dtype=np.int64)
    taxi = frame["TAXI_ID"].fillna(-1).to_numpy(dtype=np.int64)
    return {
        "cat_call_type": call_type,
        "cat_stand": np.where(call_type == 1, stand, -2),
        "cat_caller": np.where(call_type == 0, caller, -2),
        "cat_taxi": taxi,
        "cat_taxi_call_type": np.where(taxi >= 0, 4 * taxi + call_type, -1),
    }


def encode_metadata(codes, counts):
    columns = dict(codes)
    for name, frequency in counts.items():
        ids = codes[name]
        count = frequency.reindex(ids, fill_value=0).to_numpy()
        columns[name] = np.where((ids >= 0) & (count < 8), -3, ids)
        columns[f"log_count_{name}"] = np.log1p(np.where(ids >= 0, count, 0))
    return columns


def time_features(timestamp, label):
    local = pd.DatetimeIndex(pd.to_datetime(timestamp, unit="s", utc=True)).tz_convert("Europe/Lisbon")
    hour = local.hour.to_numpy() + local.minute.to_numpy() / 60
    phase = hour * (np.pi / 12)
    weekday = local.dayofweek.to_numpy()
    return {
        f"{label}_hour": hour,
        f"{label}_hour_sin": np.sin(phase),
        f"{label}_hour_cos": np.cos(phase),
        f"cat_{label}_weekday": weekday,
        f"{label}_weekend": weekday >= 5,
    }


def place_features(points, label):
    x, y = points.T
    cols = {
        f"{label}_x": x,
        f"{label}_y": y,
        f"{label}_center_km": np.hypot(x, y),
        f"{label}_airport_km": np.hypot(x - AIRPORT[0], y - AIRPORT[1]),
    }
    valid = np.isfinite(x) & np.isfinite(y)
    for scale, width in (("fine", 0.5), ("coarse", 1.75)):
        grid = np.floor(np.where(valid[:, None], points, 0) / width).astype(np.int64)
        cols[f"cat_{label}_{scale}"] = np.where(valid, grid[:, 0] * 1_000_003 + grid[:, 1], 0)
    return cols


def geometry_batch(routes, lengths):
    """Compute summaries with segmented reductions over visible points only."""
    points = (np.concatenate([route[:n] for route, n in zip(routes, lengths, strict=True)])
              - CITY_CENTER) * KM_PER_DEGREE
    ends = np.cumsum(lengths) - 1
    starts = ends - lengths + 1
    steps = np.empty(len(points), dtype=np.float64)
    steps[0] = 0
    steps[1:] = np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))
    steps[starts] = 0
    clipped_steps = np.minimum(steps, 0.65)
    paths = np.add.reduceat(clipped_steps, starts)
    cumulative = np.cumsum(clipped_steps)
    stationary = np.add.reduceat((steps < 0.025).astype(np.int32), starts) - 1
    age = lengths - 1
    origin, current = points[starts], points[ends]
    dx, dy = (current - origin).T
    direct = np.hypot(dx, dy)
    cols = {
        "elapsed": age * 15,
        "delta_x": dx,
        "delta_y": dy,
        "direct_km": direct,
        "path_km": paths,
        "path_km_per_step": paths / age,
        "direct_over_path": np.minimum(direct / np.maximum(paths, 0.025), 1),
        "stationary_fraction": stationary / age,
        "largest_step_km": np.maximum.reduceat(steps, starts),
    }
    for coord, name in zip(points.T, ("x", "y"), strict=True):
        cols[f"span_{name}"] = np.maximum.reduceat(coord, starts) - np.minimum.reduceat(coord, starts)
    for window in (1, 4, 12):
        prior = np.maximum(ends - window, starts)
        recent_dx, recent_dy = (current - points[prior]).T
        cols[f"recent_{window}_dx"] = recent_dx
        cols[f"recent_{window}_dy"] = recent_dy
        cols[f"recent_{window}_km_per_step"] = (cumulative[ends] - cumulative[prior]) / np.minimum(age, window)
    early_end = np.minimum(starts + 4, ends)
    early_dx, early_dy = (points[early_end] - origin).T
    cols["early_dx"] = early_dx
    cols["early_dy"] = early_dy
    cols["early_km_per_step"] = (cumulative[early_end] - cumulative[starts]) / np.minimum(age, 4)
    cols.update(place_features(origin, "origin"))
    cols.update(place_features(current, "current"))
    return cols


def make_features(frame, rows, lengths, codes, moving):
    timestamps = frame["TIMESTAMP"].to_numpy()[rows]
    routes = frame["POLYLINE"].to_numpy()[rows]
    columns = {name: values[rows] for name, values in codes.items()}
    columns.update(time_features(timestamps, "departure"))
    if moving:
        columns.update(time_features(timestamps + (lengths - 1) * 15, "observation"))
        batches = []
        for start in range(0, len(rows), GEOMETRY_BATCH_SIZE):
            batch = slice(start, start + GEOMETRY_BATCH_SIZE)
            batches.append(geometry_batch(routes[batch], lengths[batch]))
        columns.update({name: np.concatenate([batch[name] for batch in batches]) for name in batches[0]})
    else:
        origins = np.array([route[0] if len(route) else (np.nan, np.nan) for route in routes])
        columns.update(place_features((origins - CITY_CENTER) * KM_PER_DEGREE, "origin"))
    return pd.DataFrame({name: values if name.startswith("cat_") else values.astype(np.float32, copy=False)
                         for name, values in columns.items()}, copy=False)


def moving_prefixes(full_lengths, rng):
    """Draw moving snapshots before completion, with extra coverage at young ages."""
    rows = np.flatnonzero(full_lengths >= 3)
    if not len(rows):
        return rows, rows, np.empty(0)
    # A uniform draw in sqrt(age) puts more samples at early ages. Correct its
    # per-trip normalization so trips eligible at a given age have equal mass.
    width = np.sqrt(full_lengths[rows] - 1) - 1
    draws = 2 if len(rows) <= 80_000 else 1
    quantiles = (rng.random((draws, len(rows))) + np.arange(draws)[:, None]) / draws
    ages = np.floor((1 + quantiles * width) ** 2).astype(np.int64)
    ages = np.minimum(ages, full_lengths[rows] - 2)
    weights = width / width.mean()
    return np.tile(rows, draws), ages.ravel() + 1, np.tile(weights, draws)


def fit_model(features, log_duration, weights, moving, gpu, threads):
    params = dict(
        iterations=(600 if moving else 360) if gpu else (420 if moving else 280),
        depth=7 if moving else 6,
        learning_rate=0.08,
        l2_leaf_reg=10,
        border_count=64,
        loss_function="RMSE",
        max_ctr_complexity=1,
        one_hot_max_size=16,
        boosting_type="Plain",
        random_seed=8,
        thread_count=threads,
        allow_writing_files=False,
        verbose=False,
    )
    if gpu:
        params.update(task_type="GPU", devices="0", gpu_ram_part=0.75)
    if len(features) < 500:
        params.update(iterations=80, depth=4)
    categories = [name for name in features if name.startswith("cat_")]
    pool = Pool(features, label=log_duration, weight=weights, cat_features=categories, thread_count=threads)
    return CatBoostRegressor(**params).fit(pool)


def fit_and_predict(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Fit fold-local models and return total duration in seconds."""
    threads = int(os.environ.get("AUTORESEARCH_NUM_THREADS", "4"))
    gpu = len(train_df) >= 100_000 and get_gpu_device_count() > 0
    full = train_df["POLYLINE"].map(len).to_numpy()
    log_duration = np.log1p(train_df["TRAVEL_TIME"].to_numpy())
    codes = metadata_codes(train_df)
    counts = {name: pd.Series(codes[name]).value_counts(sort=False)
              for name in ("cat_caller", "cat_taxi", "cat_taxi_call_type")}
    codes = encode_metadata(codes, counts)

    first_rows = np.flatnonzero((full >= 2) & (log_duration > 0))
    first_model = None
    if len(first_rows) >= 2 and np.ptp(log_duration[first_rows]) > 0:
        features = make_features(train_df, first_rows, None, codes, moving=False)
        first_model = fit_model(features, log_duration[first_rows], None, False, gpu, threads)
        del features
    fallback = float(log_duration[first_rows].mean()) if len(first_rows) else 0.0

    rows, lengths, weights = moving_prefixes(full, np.random.default_rng(8))
    moving_model = None
    if len(rows) >= 2 and np.ptp(log_duration[rows]) > 0:
        features = make_features(train_df, rows, lengths, codes, moving=True)
        moving_model = fit_model(features, log_duration[rows], weights, True, gpu, threads)
        del features

    def predict(frame):
        lengths = frame["POLYLINE"].map(len).to_numpy(dtype=np.int64)
        estimates = np.full(len(frame), fallback)
        codes = encode_metadata(metadata_codes(frame), counts)
        for moving, model in ((False, first_model), (True, moving_model)):
            if model is None:
                continue
            rows = np.flatnonzero(lengths >= 2) if moving else np.flatnonzero((lengths < 2) | (moving_model is None))
            if len(rows):
                features = make_features(frame, rows, lengths[rows], codes, moving)
                estimates[rows] = model.predict(features, thread_count=threads)
        return np.maximum(np.maximum(0, lengths - 1) * 15, np.expm1(estimates))

    return predict(val_df), predict(test_df) if test_df is not None else None
