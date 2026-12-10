"""Build historical snapshot folds and bounded, label-isolated sandbox inputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


COLUMNS = ["TRIP_ID", "CALL_TYPE", "ORIGIN_CALL", "ORIGIN_STAND", "TAXI_ID",
           "TIMESTAMP", "DAY_TYPE", "MISSING_DATA", "POLYLINE"]
TARGET = "TRAVEL_TIME"
DAY = 86_400
SNAPSHOT_HOURS = (8, 10, 12, 16, 18)
TIMEZONE = "Europe/Lisbon"
DEV_TRAIN_ROWS = 12_000
SYNTHETIC_DEV_TRAIN_ROWS = 200


def read_trips(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, usecols=COLUMNS, dtype={"TRIP_ID": str})[COLUMNS]
    frame["POLYLINE"] = frame["POLYLINE"].map(lambda text: np.asarray(json.loads(text)).reshape(-1, 2))
    if frame["TRIP_ID"].isna().any():
        raise ValueError(f"Expected trip IDs in {path}")
    if not pd.api.types.is_bool_dtype(frame["MISSING_DATA"]):
        raise ValueError(f"Expected boolean MISSING_DATA in {path}")
    return frame


def elapsed_time(frame: pd.DataFrame) -> np.ndarray:
    return np.maximum(0, frame["POLYLINE"].map(len).to_numpy() - 1) * 15


def synthetic_trips(days: int = 14, seed: int = 40) -> tuple[pd.DataFrame, list[int]]:
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2014-04-01", tz="UTC").timestamp()
    rows = []
    for day in range(days):
        for hour in SNAPSHOT_HOURS:
            for index in range(36):
                call = rng.choice(["A", "B", "C"], p=[0.23, 0.33, 0.44])
                departure = int(start + day * DAY + hour * 3600 + rng.integers(-900, 900))
                steps = int(np.clip(rng.lognormal(3.8 + (0.4 if hour >= 16 else 0), 0.72), 2, 360))
                longitude = rng.normal(-8.625, 0.023)
                latitude = rng.normal(41.155, 0.016)
                heading = rng.uniform(0, 2 * np.pi)
                speed = rng.uniform(0.00045, 0.0018)
                course = heading + np.cumsum(rng.normal(0, 0.13, steps))
                offsets = speed * np.stack([np.cos(course), np.sin(course)], axis=1)
                points = np.r_[[[longitude, latitude]], [longitude, latitude] + offsets.cumsum(axis=0)]
                rows.append((f"mock-{day}-{hour}-{index}", call,
                             int(rng.integers(100, 300)) if call == "A" else None,
                             int(rng.integers(1, 65)) if call == "B" else None,
                             int(rng.integers(1, 450)), departure, "A", False,
                             points.round(6)))
    cutoffs = [int(start + (days - 6 + fold) * DAY + hour * 3600)
               for fold, hour in enumerate(SNAPSHOT_HOURS)]
    cutoffs.append(int(start + (days - 1) * DAY + 16 * 3600))
    return pd.DataFrame(rows, columns=COLUMNS), cutoffs


def complete_trips(trips: pd.DataFrame) -> pd.DataFrame:
    trips = trips.loc[~trips["MISSING_DATA"] & trips["POLYLINE"].map(len).gt(0)].copy()
    trips[TARGET] = elapsed_time(trips)
    return trips.sort_values("TIMESTAMP", kind="stable").reset_index(drop=True)


def snapshot(trips: pd.DataFrame, cutoff: int) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    ends = trips["TIMESTAMP"] + trips[TARGET]
    train = trips.loc[ends < cutoff].reset_index(drop=True)
    active = trips.loc[(trips["TIMESTAMP"] <= cutoff) & (ends > cutoff)]
    val = active[COLUMNS].copy().reset_index(drop=True)
    prefix_lengths = ((cutoff - val["TIMESTAMP"]) // 15 + 1).to_numpy()
    val["POLYLINE"] = [points[:length] for points, length in zip(val["POLYLINE"], prefix_lengths, strict=True)]
    if train.empty or val.empty:
        raise ValueError(f"Snapshot {cutoff} requires both completed and active trips")
    return train, val, active[TARGET].to_numpy()


def multi_snapshot(trips: pd.DataFrame, train_cutoff: int,
                   snapshot_cutoffs: list[int]) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    ends = trips["TIMESTAMP"] + trips[TARGET]
    train = trips.loc[ends < train_cutoff].reset_index(drop=True)
    vals = []
    targets = []
    seen_indices: set[int] = set()
    for cutoff in snapshot_cutoffs:
        if cutoff < train_cutoff:
            raise ValueError(f"Snapshot cutoff {cutoff} precedes training cutoff {train_cutoff}")
        mask = (trips["TIMESTAMP"] <= cutoff) & (ends > cutoff)
        active = trips.loc[mask]
        if seen_indices:
            active = active.loc[~active.index.isin(seen_indices)]
        seen_indices.update(active.index.tolist())
        if active.empty:
            continue
        part = active[COLUMNS].copy().reset_index(drop=True)
        prefix_lengths = ((cutoff - part["TIMESTAMP"]) // 15 + 1).to_numpy()
        part["POLYLINE"] = [points[:length] for points, length in zip(part["POLYLINE"], prefix_lengths, strict=True)]
        vals.append(part)
        targets.append(active[TARGET].to_numpy())
    if train.empty or not vals:
        raise ValueError(f"Fold cutoff {train_cutoff} requires both completed and active trips")
    return train, pd.concat(vals, ignore_index=True), np.concatenate(targets)


def _official_schedules(test_path: Path) -> list[tuple[int, int, int, int]]:
    schedules = [(index, hour, 0, 0) for index, hour in enumerate(SNAPSHOT_HOURS)]
    if test_path.exists():
        test = read_trips(test_path)
        last_point = test["TIMESTAMP"] + elapsed_time(test)
        times = pd.to_datetime(last_point, unit="s", utc=True).dt.tz_convert(TIMEZONE)
        snapshots = times.groupby(times.dt.date).max().sort_values()
        if len(snapshots) != len(SNAPSHOT_HOURS):
            raise ValueError("Official test.csv must contain five snapshot dates")
        schedules = [(date.weekday(), date.hour, date.minute, date.second) for date in snapshots]
    return schedules


def _week_snapshots(monday_local: pd.Timestamp,
                    schedules: list[tuple[int, int, int, int]]) -> tuple[int, list[int]]:
    base = monday_local.tz_localize(None)
    train_cutoff = int(base.tz_localize(TIMEZONE).timestamp())
    snaps = sorted(
        int((base + pd.Timedelta(days=wd, hours=hr, minutes=mn, seconds=sc)).tz_localize(TIMEZONE).timestamp())
        for wd, hr, mn, sc in schedules
    )
    return train_cutoff, snaps


def historical_fold_snapshots(trips: pd.DataFrame, test_path: Path,
                              *, num_folds: int = 5) -> tuple[list[tuple[int, list[int]]], tuple[int, list[int]]]:
    """Return 5 chronological weekly folds (each matching all 5 official snapshot regimes)
    plus an earlier disjoint dev week 8 weeks before fold 0."""
    schedules = _official_schedules(test_path)
    dates = pd.to_datetime(trips["TIMESTAMP"], unit="s", utc=True).dt.tz_convert(TIMEZONE)
    last_complete_day = dates.max().normalize() - pd.DateOffset(days=7)
    last_monday = last_complete_day - pd.DateOffset(days=last_complete_day.weekday())
    folds = []
    for index in range(num_folds):
        monday = last_monday - pd.DateOffset(weeks=num_folds - 1 - index)
        folds.append(_week_snapshots(monday, schedules))
    dev_monday = last_monday - pd.DateOffset(weeks=num_folds - 1 + 8)
    dev_fold = _week_snapshots(dev_monday, schedules)
    return folds, dev_fold


def historical_cutoffs(trips: pd.DataFrame, test_path: Path) -> list[int]:
    folds, _ = historical_fold_snapshots(trips, test_path)
    return [cutoff for cutoff, _ in folds]


def prepare(raw_dir: Path, prepared_dir: Path, sample_dir: Path, private_dir: Path,
            synthetic: bool = False) -> None:
    if synthetic:
        trips, cutoffs = synthetic_trips()
        trips = complete_trips(trips)
        fold_specs = [(cutoff, [cutoff]) for cutoff in cutoffs[:5]]
        dev_cutoff = cutoffs[0] - 2 * DAY
        dev_spec = (dev_cutoff, [dev_cutoff])
        holdout_cutoff = cutoffs[-1]
    else:
        trips = complete_trips(read_trips(raw_dir / "train.csv"))
        fold_specs, dev_spec = historical_fold_snapshots(trips, raw_dir / "test.csv")
        holdout_cutoff = None

    fold_cutoffs = [cutoff for cutoff, _ in fold_specs]
    if len(fold_cutoffs) != 5 or any(left >= right for left, right in zip(fold_cutoffs, fold_cutoffs[1:])):
        raise ValueError("Expected five distinct chronological validation folds")
    if private_dir.resolve().is_relative_to(prepared_dir.resolve()) or private_dir.resolve().is_relative_to(sample_dir.resolve()):
        raise ValueError("The private directory must be outside prepared and sample directories")

    prepared_dir.mkdir(parents=True, exist_ok=True)
    sample_dir.mkdir(parents=True, exist_ok=True)
    if synthetic and holdout_cutoff is not None:
        trips, holdout, private_targets = snapshot(trips, holdout_cutoff)

    trips.to_pickle(prepared_dir / "train.pkl")
    for fold, (train_cutoff, snap_cutoffs) in enumerate(fold_specs):
        train, val, targets = multi_snapshot(trips, train_cutoff, snap_cutoffs)
        if fold == 0:
            train.sample(n=min(96, len(train)), random_state=0).to_pickle(sample_dir / "train.pkl")
            val.head(16).to_pickle(sample_dir / "val.pkl")
        val.to_pickle(prepared_dir / f"val_{fold}.pkl")
        np.save(prepared_dir / f"targets_{fold}.npy", targets, allow_pickle=False)

    # Build an internal sandbox dev slice strictly earlier than Fold 0 (zero validation overlap).
    dev_train_cutoff, dev_snaps = dev_spec
    dev_train_full, dev_val, dev_targets = multi_snapshot(trips, dev_train_cutoff, dev_snaps)
    max_dev_rows = SYNTHETIC_DEV_TRAIN_ROWS if synthetic else DEV_TRAIN_ROWS
    dev_train = dev_train_full.sample(n=min(max_dev_rows, len(dev_train_full)), random_state=7).reset_index(drop=True)
    dev_train.to_pickle(sample_dir / "dev_train.pkl")
    dev_val.to_pickle(sample_dir / "dev_val.pkl")
    np.save(sample_dir / "dev_targets.npy", dev_targets, allow_pickle=False)

    if synthetic:
        private_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        private_dir.chmod(0o700)
        holdout.to_pickle(private_dir / "test.pkl")
        np.save(private_dir / "targets.npy", private_targets, allow_pickle=False)
        for name in ("test.pkl", "targets.npy"):
            (private_dir / name).chmod(0o600)

    metadata = {
        "synthetic": synthetic,
        "cutoffs": fold_cutoffs,
        "fold_snapshots": [snaps for _, snaps in fold_specs],
        "dev_cutoff": dev_train_cutoff,
    }
    (prepared_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--prepared-dir", type=Path, default=Path("data/prepared"))
    parser.add_argument("--sample-dir", type=Path, default=Path("data/sample"))
    parser.add_argument("--private-dir", type=Path, default=Path("private_test"))
    args = parser.parse_args()
    prepare(args.raw_dir, args.prepared_dir, args.sample_dir, args.private_dir, args.synthetic)


if __name__ == "__main__":
    main()
