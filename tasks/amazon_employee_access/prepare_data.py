"""Prepare stratified 5-fold validation inputs for Amazon Employee Access Challenge."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


TARGET = "ACTION"
TEST_ID_COL = "id"
SUBMISSION_ID_COL = "Id"
SUBMISSION_TARGET_COL = "Action"
FEATURE_COLUMNS = [
    "RESOURCE",
    "MGR_ID",
    "ROLE_ROLLUP_1",
    "ROLE_ROLLUP_2",
    "ROLE_DEPTNAME",
    "ROLE_TITLE",
    "ROLE_FAMILY_DESC",
    "ROLE_FAMILY",
    "ROLE_CODE",
]
N_FOLDS = 5
SPLIT_SEED = 42


def read_requests(path: Path, *, labeled: bool) -> pd.DataFrame:
    frame = pd.read_csv(path)
    expected = [TARGET, *FEATURE_COLUMNS] if labeled else [TEST_ID_COL, *FEATURE_COLUMNS]
    if list(frame.columns) != expected:
        missing = sorted(set(expected) - set(frame.columns))
        extra = sorted(set(frame.columns) - set(expected))
        raise ValueError(f"Unexpected schema in {path}: missing={missing[:5]}, extra={extra[:5]}")
    for col in FEATURE_COLUMNS:
        frame[col] = frame[col].astype(np.int64)
    if labeled:
        frame[TARGET] = frame[TARGET].astype(np.int64)
        if not frame[TARGET].isin([0, 1]).all():
            raise ValueError(f"{TARGET} must be binary integers in {{0, 1}}")
        return frame[[*FEATURE_COLUMNS, TARGET]]
    frame[TEST_ID_COL] = frame[TEST_ID_COL].astype(np.int64)
    return frame[[TEST_ID_COL, *FEATURE_COLUMNS]]


def synthetic_frame(n_rows: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_res, n_mgr, n_dept, n_title = 120, 80, 30, 25
    res = rng.integers(10_000, 10_000 + n_res, size=n_rows, dtype=np.int64)
    mgr = rng.integers(20_000, 20_000 + n_mgr, size=n_rows, dtype=np.int64)
    rollup1 = rng.integers(100, 112, size=n_rows, dtype=np.int64)
    rollup2 = rollup1 * 10 + rng.integers(0, 4, size=n_rows, dtype=np.int64)
    dept = rng.integers(30_000, 30_000 + n_dept, size=n_rows, dtype=np.int64)
    title = rng.integers(40_000, 40_000 + n_title, size=n_rows, dtype=np.int64)
    fam = rng.integers(50_000, 50_010, size=n_rows, dtype=np.int64)
    fam_desc = fam * 100 + rng.integers(0, 20, size=n_rows, dtype=np.int64)
    # 1-to-1 bijection matching ROLE_TITLE <-> ROLE_CODE in the official dataset
    role_code = title + 100_000

    res_eff = rng.normal(0.0, 0.9, size=n_res)[res - 10_000]
    mgr_eff = rng.normal(0.0, 1.1, size=n_mgr)[mgr - 20_000]
    dept_eff = rng.normal(0.0, 0.5, size=n_dept)[dept - 30_000]
    pair_eff = np.where((res % 7 == 0) & (mgr % 5 == 0), -2.2, 0.0)
    logit = 2.9 + res_eff + mgr_eff + dept_eff + pair_eff + rng.normal(0.0, 0.7, size=n_rows)
    prob = 1.0 / (1.0 + np.exp(-logit))
    action = (rng.random(n_rows) < prob).astype(np.int64)

    return pd.DataFrame(
        {
            "RESOURCE": res,
            "MGR_ID": mgr,
            "ROLE_ROLLUP_1": rollup1,
            "ROLE_ROLLUP_2": rollup2,
            "ROLE_DEPTNAME": dept,
            "ROLE_TITLE": title,
            "ROLE_FAMILY_DESC": fam_desc,
            "ROLE_FAMILY": fam,
            "ROLE_CODE": role_code,
            TARGET: action,
        },
        columns=[*FEATURE_COLUMNS, TARGET],
    )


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

    (prepared / "metadata.json").write_text(
        json.dumps(
            {
                "n_folds": N_FOLDS,
                "split_seed": SPLIT_SEED,
                "synthetic": synthetic,
                "train_rows": len(frame),
                "fold_sizes": fold_sizes,
            },
            indent=2,
        )
    )

    # Bounded smoke-test sample for check_solution.py contract check
    rng = np.random.default_rng(SPLIT_SEED)
    f0_train = frame.loc[fold_ids != 0].reset_index(drop=True)
    smoke_n = min(1000, max(120, len(f0_train) // 3))
    smoke_val_n = min(250, max(40, len(f0_train) - smoke_n))
    perm = rng.permutation(len(f0_train))
    f0_train.iloc[perm[:smoke_n]].reset_index(drop=True).to_pickle(sample / "train.pkl")
    f0_train.iloc[perm[smoke_n : smoke_n + smoke_val_n]][FEATURE_COLUMNS].reset_index(drop=True).to_pickle(
        sample / "val.pkl"
    )

    # Fast local dev slice (folds 1..3 train -> fold 4 val)
    dev_tr = frame.loc[np.isin(fold_ids, [1, 2, 3])].reset_index(drop=True)
    dev_va = frame.loc[fold_ids == 4].reset_index(drop=True)
    dev_tr.to_pickle(sample / "dev_train.pkl")
    dev_va[FEATURE_COLUMNS].to_pickle(sample / "dev_val.pkl")
    np.save(sample / "dev_targets.npy", dev_va[TARGET].to_numpy(dtype=np.int64), allow_pickle=False)


def prepare(raw: Path, prepared: Path, sample: Path, private: Path, *, synthetic: bool) -> None:
    if synthetic:
        frame = synthetic_frame(1600, seed=101)
        build_splits(frame, prepared, sample, synthetic=True)
        holdout = synthetic_frame(400, seed=202)
        private.mkdir(parents=True, exist_ok=True)
        holdout_test = holdout[FEATURE_COLUMNS].copy()
        holdout_test.insert(0, TEST_ID_COL, np.arange(1, len(holdout_test) + 1, dtype=np.int64))
        holdout_test.to_pickle(private / "test.pkl")
        np.save(private / "targets.npy", holdout[TARGET].to_numpy(dtype=np.int64), allow_pickle=False)
        return
    frame = read_requests(raw / "train.csv", labeled=True)
    build_splits(frame, prepared, sample, synthetic=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/amazon/raw"))
    parser.add_argument("--prepared-dir", type=Path, default=Path("data/amazon/prepared"))
    parser.add_argument("--sample-dir", type=Path, default=Path("data/amazon/sample"))
    parser.add_argument("--private-dir", type=Path, default=Path("data/amazon/private_test"))
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()
    prepare(args.raw_dir, args.prepared_dir, args.sample_dir, args.private_dir, synthetic=args.synthetic)


if __name__ == "__main__":
    main()
