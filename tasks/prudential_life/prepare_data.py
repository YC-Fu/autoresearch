"""Prepare stratified 5-fold validation inputs for Prudential Life Insurance Assessment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


TARGET = "Response"
ID_COL = "Id"
PRODUCT_INFO_2_VALUES = (
    "A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8",
    "B1", "B2", "C1", "C2", "C3", "C4",
    "D1", "D2", "D3", "D4", "E1",
)
NULLABLE_COLUMNS = (
    "Employment_Info_1", "Employment_Info_4", "Employment_Info_6",
    "Insurance_History_5",
    "Family_Hist_2", "Family_Hist_3", "Family_Hist_4", "Family_Hist_5",
    "Medical_History_1", "Medical_History_10", "Medical_History_15",
    "Medical_History_24", "Medical_History_32",
)
FEATURE_COLUMNS = [
    "Id",
    *(f"Product_Info_{i}" for i in range(1, 8)),
    "Ins_Age", "Ht", "Wt", "BMI",
    *(f"Employment_Info_{i}" for i in range(1, 7)),
    *(f"InsuredInfo_{i}" for i in range(1, 8)),
    "Insurance_History_1", "Insurance_History_2", "Insurance_History_3",
    "Insurance_History_4", "Insurance_History_5",
    "Insurance_History_7", "Insurance_History_8", "Insurance_History_9",
    *(f"Family_Hist_{i}" for i in range(1, 6)),
    *(f"Medical_History_{i}" for i in range(1, 42)),
    *(f"Medical_Keyword_{i}" for i in range(1, 49)),
]
N_FOLDS = 5
SPLIT_SEED = 42


def read_applicants(path: Path, *, labeled: bool) -> pd.DataFrame:
    frame = pd.read_csv(path)
    expected = [*FEATURE_COLUMNS, TARGET] if labeled else FEATURE_COLUMNS
    if list(frame.columns) != expected:
        missing = sorted(set(expected) - set(frame.columns))
        extra = sorted(set(frame.columns) - set(expected))
        raise ValueError(f"Unexpected schema in {path}: missing={missing[:5]}, extra={extra[:5]}")
    frame["Product_Info_2"] = frame["Product_Info_2"].astype(object)
    if labeled:
        frame[TARGET] = frame[TARGET].astype(np.int64)
        if not frame[TARGET].between(1, 8).all():
            raise ValueError(f"{TARGET} must be integers in 1..8")
    return frame


def synthetic_frame(n_rows: int, seed: int, *, id_start: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data: dict[str, object] = {"Id": np.arange(id_start, id_start + n_rows, dtype=np.int64)}
    data["Product_Info_1"] = rng.choice([1, 2], size=n_rows, p=[0.97, 0.03]).astype(np.int64)
    p2 = rng.choice(PRODUCT_INFO_2_VALUES, size=n_rows)
    data["Product_Info_2"] = p2.astype(object)
    data["Product_Info_3"] = rng.integers(1, 39, size=n_rows, dtype=np.int64)
    data["Product_Info_4"] = np.clip(rng.beta(1.5, 3.0, size=n_rows), 0.0, 1.0)
    data["Product_Info_5"] = rng.choice([2, 3], size=n_rows, p=[0.99, 0.01]).astype(np.int64)
    data["Product_Info_6"] = rng.choice([1, 3], size=n_rows, p=[0.15, 0.85]).astype(np.int64)
    data["Product_Info_7"] = rng.choice([1, 2, 3], size=n_rows, p=[0.98, 0.01, 0.01]).astype(np.int64)

    age = np.clip(rng.normal(0.42, 0.19, size=n_rows), 0.0, 1.0)
    ht = np.clip(rng.normal(0.71, 0.07, size=n_rows), 0.3, 1.0)
    bmi = np.clip(rng.normal(0.47, 0.12, size=n_rows), 0.1, 1.0)
    wt = np.clip(bmi * ht * 0.8 + rng.normal(0.0, 0.03, size=n_rows), 0.1, 1.0)
    data["Ins_Age"] = age
    data["Ht"] = ht
    data["Wt"] = wt
    data["BMI"] = bmi

    data["Employment_Info_1"] = np.clip(rng.lognormal(-2.8, 0.8, size=n_rows), 0.0, 1.0)
    data["Employment_Info_2"] = rng.integers(1, 38, size=n_rows, dtype=np.int64)
    data["Employment_Info_3"] = rng.choice([1, 3], size=n_rows, p=[0.85, 0.15]).astype(np.int64)
    data["Employment_Info_4"] = np.where(rng.random(n_rows) < 0.11, np.nan, np.clip(rng.exponential(0.03, size=n_rows), 0.0, 1.0))
    data["Employment_Info_5"] = rng.choice([2, 3], size=n_rows, p=[0.85, 0.15]).astype(np.int64)
    data["Employment_Info_6"] = np.where(rng.random(n_rows) < 0.18, np.nan, np.clip(rng.beta(1.5, 2.0, size=n_rows), 0.0, 1.0))

    for i in range(1, 8):
        data[f"InsuredInfo_{i}"] = rng.integers(1, 4, size=n_rows, dtype=np.int64)

    for i in (1, 2, 3, 4, 7, 8, 9):
        data[f"Insurance_History_{i}"] = rng.integers(1, 4, size=n_rows, dtype=np.int64)
    data["Insurance_History_5"] = np.where(rng.random(n_rows) < 0.43, np.nan, np.clip(rng.exponential(0.002, size=n_rows), 0.0, 1.0))

    data["Family_Hist_1"] = rng.choice([1, 2, 3], size=n_rows, p=[0.05, 0.35, 0.60]).astype(np.int64)
    for i, na_rate in ((2, 0.48), (3, 0.58), (4, 0.32), (5, 0.70)):
        data[f"Family_Hist_{i}"] = np.where(rng.random(n_rows) < na_rate, np.nan, np.clip(rng.normal(0.45, 0.15, size=n_rows), 0.0, 1.0))

    mh_nullable = {1: 0.15, 10: 0.99, 15: 0.75, 24: 0.94, 32: 0.98}
    for i in range(1, 42):
        if i in mh_nullable:
            vals = rng.integers(0, 240, size=n_rows).astype(np.float64)
            data[f"Medical_History_{i}"] = np.where(rng.random(n_rows) < mh_nullable[i], np.nan, vals)
        elif i == 2:
            data[f"Medical_History_{i}"] = rng.integers(1, 648, size=n_rows, dtype=np.int64)
        else:
            data[f"Medical_History_{i}"] = rng.integers(1, 4, size=n_rows, dtype=np.int64)

    kw_sum = np.zeros(n_rows, dtype=np.float64)
    for i in range(1, 49):
        p_hit = 0.20 if i in (3, 15, 23, 25) else 0.03
        col = (rng.random(n_rows) < p_hit).astype(np.int64)
        data[f"Medical_Keyword_{i}"] = col
        kw_sum += col * (1.8 if i == 15 else 0.4)

    # Ordinal latent risk score correlated with BMI, Ins_Age, Medical_History_4/23, Medical_Keyword_15, Product_Info_4
    p4 = np.asarray(data["Product_Info_4"], dtype=np.float64)
    mh4 = (np.asarray(data["Medical_History_4"]) == 2).astype(np.float64)
    mh23 = (np.asarray(data["Medical_History_23"]) == 3).astype(np.float64)
    p2_code = np.array([1.0 if s.startswith("D") else (-0.4 if s.startswith("A") else 0.2) for s in p2])
    latent = (
        6.8
        - 3.8 * (bmi - 0.45)
        - 1.9 * (age - 0.42)
        + 1.3 * p4
        + 0.7 * mh4
        + 0.5 * mh23
        - 0.65 * kw_sum
        + 0.35 * p2_code
        + rng.normal(0.0, 1.15, size=n_rows)
    )
    # Cutoffs matching non-uniform Prudential class frequencies (rare 3 and 4, frequent 8)
    cutoffs = np.quantile(latent, [0.105, 0.215, 0.232, 0.256, 0.348, 0.537, 0.672])
    data[TARGET] = (np.digitize(latent, cutoffs) + 1).astype(np.int64)
    return pd.DataFrame(data, columns=[*FEATURE_COLUMNS, TARGET])


def build_splits(frame: pd.DataFrame, prepared: Path, sample: Path, *, synthetic: bool) -> None:
    prepared.mkdir(parents=True, exist_ok=True)
    sample.mkdir(parents=True, exist_ok=True)
    frame = frame.reset_index(drop=True)
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SPLIT_SEED)
    fold_ids = np.full(len(frame), -1, dtype=np.int64)
    for fold, (_, val_idx) in enumerate(skf.split(frame, frame[TARGET])):
        fold_ids[val_idx] = fold
    assert (fold_ids >= 0).all()

    frame.to_pickle(prepared / "train.pkl")
    np.save(prepared / "fold_ids.npy", fold_ids, allow_pickle=False)
    fold_sizes = []
    for fold in range(N_FOLDS):
        val_mask = fold_ids == fold
        val = frame.loc[val_mask].reset_index(drop=True)
        val[FEATURE_COLUMNS].to_pickle(prepared / f"val_{fold}.pkl")
        np.save(prepared / f"targets_{fold}.npy", val[TARGET].to_numpy(dtype=np.int64), allow_pickle=False)
        fold_sizes.append(int(val_mask.sum()))

    (prepared / "metadata.json").write_text(json.dumps(
        {"n_folds": N_FOLDS, "split_seed": SPLIT_SEED, "synthetic": synthetic,
         "train_rows": len(frame), "fold_sizes": fold_sizes},
        indent=2,
    ))

    # Smoke-test sample and bounded internal dev slice for check_solution.py
    rng = np.random.default_rng(SPLIT_SEED)
    f0_train = frame.loc[fold_ids != 0].reset_index(drop=True)
    smoke_n = min(1000, max(120, len(f0_train) // 3))
    smoke_val_n = min(250, max(40, len(f0_train) - smoke_n))
    perm = rng.permutation(len(f0_train))
    f0_train.iloc[perm[:smoke_n]].reset_index(drop=True).to_pickle(sample / "train.pkl")
    f0_train.iloc[perm[smoke_n:smoke_n + smoke_val_n]][FEATURE_COLUMNS].reset_index(drop=True).to_pickle(sample / "val.pkl")

    # Fast local dev check (subset of folds 1..3 train -> subset of fold 4 val)
    dev_pool_train = frame.loc[np.isin(fold_ids, [1, 2, 3])].reset_index(drop=True)
    dev_pool_val = frame.loc[fold_ids == 4].reset_index(drop=True)
    dev_tr_n = min(16000, len(dev_pool_train))
    dev_va_n = min(4000, len(dev_pool_val))
    dev_tr = dev_pool_train.sample(n=dev_tr_n, random_state=SPLIT_SEED).reset_index(drop=True)
    dev_va = dev_pool_val.sample(n=dev_va_n, random_state=SPLIT_SEED).reset_index(drop=True)
    dev_tr.to_pickle(sample / "dev_train.pkl")
    dev_va[FEATURE_COLUMNS].to_pickle(sample / "dev_val.pkl")
    np.save(sample / "dev_targets.npy", dev_va[TARGET].to_numpy(dtype=np.int64), allow_pickle=False)


def prepare(raw: Path, prepared: Path, sample: Path, private: Path, *, synthetic: bool) -> None:
    if synthetic:
        frame = synthetic_frame(1500, seed=101, id_start=1)
        build_splits(frame, prepared, sample, synthetic=True)
        holdout = synthetic_frame(300, seed=202, id_start=100_000)
        private.mkdir(parents=True, exist_ok=True)
        holdout[FEATURE_COLUMNS].to_pickle(private / "test.pkl")
        np.save(private / "targets.npy", holdout[TARGET].to_numpy(dtype=np.int64), allow_pickle=False)
        return
    frame = read_applicants(raw / "train.csv", labeled=True)
    build_splits(frame, prepared, sample, synthetic=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/prudential/raw"))
    parser.add_argument("--prepared-dir", type=Path, default=Path("data/prudential/prepared"))
    parser.add_argument("--sample-dir", type=Path, default=Path("data/prudential/sample"))
    parser.add_argument("--private-dir", type=Path, default=Path("data/prudential/private_test"))
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()
    prepare(args.raw_dir, args.prepared_dir, args.sample_dir, args.private_dir, synthetic=args.synthetic)


if __name__ == "__main__":
    main()
