"""Build historical snapshot folds and small, label-free candidate inputs."""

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


def read_trips(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, usecols=COLUMNS, dtype={"TRIP_ID": str})[COLUMNS]
    frame["POLYLINE"] = frame["POLYLINE"].map(lambda text: np.asarray(json.loads(text)).reshape(-1, 2))
    if not frame["TRIP_ID"].is_unique or frame["TRIP_ID"].isna().any():
        raise ValueError(f"Expected unique trip IDs in {path}")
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


def historical_cutoffs(trips: pd.DataFrame, test_path: Path) -> list[int]:
    # Match each test snapshot's weekday and local time on five distinct historical weeks.
    # Timestamps are Unix seconds. Match local clock time across daylight saving changes.
    timezone = "Europe/Lisbon"
    dates = pd.to_datetime(trips["TIMESTAMP"], unit="s", utc=True).dt.tz_convert(timezone)
    last_day = dates.max().normalize() - pd.DateOffset(days=1)
    schedules = [(index, hour, 0, 0) for index, hour in enumerate(SNAPSHOT_HOURS)]
    if test_path.exists():
        test = read_trips(test_path)
        last_point = test["TIMESTAMP"] + elapsed_time(test)
        times = pd.to_datetime(last_point, unit="s", utc=True).dt.tz_convert(timezone)
        snapshots = times.groupby(times.dt.date).max().sort_values()
        if len(snapshots) != len(SNAPSHOT_HOURS):
            raise ValueError("Official test.csv must contain five snapshot dates")
        schedules = [(date.weekday(), date.hour, date.minute, date.second) for date in snapshots]
    cutoffs = []
    for index, (weekday, hour, minute, second) in enumerate(schedules):
        anchor = last_day - pd.DateOffset(weeks=len(schedules) - index - 1)
        date = anchor - pd.DateOffset(days=(anchor.weekday() - weekday) % 7)
        clock = date.tz_localize(None) + pd.Timedelta(hours=hour, minutes=minute, seconds=second)
        cutoffs.append(int(clock.tz_localize(timezone).timestamp()))
    return cutoffs


def prepare(raw_dir: Path, prepared_dir: Path, sample_dir: Path, private_dir: Path,
            synthetic: bool = False) -> None:
    if synthetic:
        trips, cutoffs = synthetic_trips()
        trips = complete_trips(trips)
    else:
        trips = complete_trips(read_trips(raw_dir / "train.csv"))
        cutoffs = historical_cutoffs(trips, raw_dir / "test.csv")
    folds = cutoffs[:5]
    if len(folds) != 5 or any(left >= right for left, right in zip(folds, folds[1:])):
        raise ValueError("Expected five distinct chronological validation snapshots")
    if private_dir.resolve().is_relative_to(prepared_dir.resolve()) or private_dir.resolve().is_relative_to(sample_dir.resolve()):
        raise ValueError("The private directory must be outside prepared and sample directories")
    prepared_dir.mkdir(parents=True, exist_ok=True)
    # A single training corpus avoids storing mostly identical million-row folds.
    if synthetic:
        trips, holdout, private_targets = snapshot(trips, cutoffs[-1])
    trips.to_pickle(prepared_dir / "train.pkl")
    for fold, cutoff in enumerate(folds):
        train, val, targets = snapshot(trips, cutoff)
        if fold == 0:
            sample_dir.mkdir(parents=True, exist_ok=True)
            train.sample(n=min(96, len(train)), random_state=0).to_pickle(sample_dir / "train.pkl")
            val.head(16).to_pickle(sample_dir / "val.pkl")
        val.to_pickle(prepared_dir / f"val_{fold}.pkl")
        np.save(prepared_dir / f"targets_{fold}.npy", targets, allow_pickle=False)
    if synthetic:
        private_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        private_dir.chmod(0o700)
        holdout.to_pickle(private_dir / "test.pkl")
        np.save(private_dir / "targets.npy", private_targets, allow_pickle=False)
        for name in ("test.pkl", "targets.npy"):
            (private_dir / name).chmod(0o600)
    (prepared_dir / "metadata.json").write_text(json.dumps({"synthetic": synthetic, "cutoffs": folds}, indent=2))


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
