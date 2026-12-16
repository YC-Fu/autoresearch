"""PKDD15 Taxi v5 tests: evaluate, nested-CV log-space Ridge Stacking, check_solution, and EDA."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tasks.pkdd15_taxi.evaluate import (
    ValidationData,
    evaluate,
    evaluate_ensemble,
    generate_eda,
)
from tasks.pkdd15_taxi.final_test import final_test, final_test_ensemble
from tasks.pkdd15_taxi.prepare_data import (
    DAY,
    EMBARGO_DAYS,
    TARGET,
    complete_trips,
    prepare,
    purged_multi_snapshot,
    purged_seasonal_fold_snapshots,
    synthetic_trips,
)


@pytest.fixture(scope="module")
def taxi_env(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("taxi_v5")
    prepared = root / "prepared"
    sample = root / "sample"
    private = root / "private_test"
    prepare(root / "raw", prepared, sample, private, synthetic=True)
    return {"root": root, "prepared": prepared, "sample": sample, "private": private}


def test_taxi_evaluate_stacking_eda_and_final_test(taxi_env: dict[str, Path], tmp_path: Path):
    data = ValidationData(taxi_env["prepared"])
    try:
        base_code = Path("tasks/pkdd15_taxi/baseline/solution.py").read_text()
        sol1 = tmp_path / "sol1.py"
        sol1.write_text(base_code)
        sol2 = tmp_path / "sol2.py"
        sol2.write_text(base_code.replace("PREDICTION_SCALE = 1.0", "PREDICTION_SCALE = 1.15"))

        out1 = tmp_path / "out1"
        out2 = tmp_path / "out2"
        r1 = evaluate(sol1, data, out1, timeout_s=30.0, num_threads=2)
        r2 = evaluate(sol2, data, out2, timeout_s=30.0, num_threads=2)
        assert r1["status"] == "evaluated"
        assert r2["status"] == "evaluated"

        ens = evaluate_ensemble(data, [
            {"program_id": 1, "oof": np.load(out1 / "oof_preds.npy")},
            {"program_id": 2, "oof": np.load(out2 / "oof_preds.npy")},
        ])
        assert ens.extra["method"] in {"single", "linear_blend", "ridge_stacking"}
        assert np.isfinite(ens.ensemble_metric)

        eda_md = generate_eda(data, r1)
        assert "Domain EDA (PKDD15 Taxi Trip Time)" in eda_md

        ft_single = final_test(
            sol1, taxi_env["prepared"], tmp_path / "ft_single",
            raw_dir=tmp_path, private_dir=taxi_env["private"],
            timeout_s=30.0, num_threads=2,
        )
        assert "primary_metric" in ft_single
        assert (tmp_path / "ft_single" / "submission.csv").is_file()

        ft_ens = final_test_ensemble(
            [
                {"program_id": 1, "branch": "b1", "solution_path": sol1, "oof_path": out1 / "oof_preds.npy"},
                {"program_id": 2, "branch": "b2", "solution_path": sol2, "oof_path": out2 / "oof_preds.npy"},
            ],
            taxi_env["prepared"], tmp_path / "ft_ens",
            raw_dir=tmp_path, private_dir=taxi_env["private"],
            timeout_s=30.0, num_threads=2,
        )
        assert ft_ens["ensemble_method"] in {"single", "linear_blend", "ridge_stacking"}
        assert (tmp_path / "ft_ens" / "submission.csv").is_file()
    finally:
        data.close()


def test_taxi_check_solution_normal_and_no_feedback(taxi_env: dict[str, Path], tmp_path: Path):
    sb = tmp_path / "sb"
    (sb / "workspace").mkdir(parents=True)
    os.symlink(taxi_env["sample"], sb / "data_sample")
    check_script = Path("tasks/pkdd15_taxi/check_solution.py").resolve()
    (sb / "check_solution.py").write_text(check_script.read_text())
    (sb / "workspace" / "solution.py").write_text(Path("tasks/pkdd15_taxi/baseline/solution.py").read_text())
    (sb / "workspace" / "hypothesis.json").write_text(json.dumps({
        "hypothesis": "Baseline check",
        "rationale": "Verify sandbox",
        "axis": "baseline",
        "expected_slice_impact": "None",
        "changes": ["Baseline"],
    }))

    (sb / "parent_dev_ref.json").write_text(json.dumps({"parent_id": 1, "parent_dev_metric": 0.70}))

    proc = subprocess.run([sys.executable, "check_solution.py"], cwd=sb, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert "OK dev_slice:" in proc.stdout
    assert "overfit_gap=" not in proc.stdout
    assert "vs_parent_dev=" in proc.stdout

    proc_nf = subprocess.run(
        [sys.executable, "check_solution.py", "--no-feedback"],
        cwd=sb, capture_output=True, text=True, check=False,
    )
    assert proc_nf.returncode == 0, proc_nf.stderr
    assert "OK feedback_disabled:" in proc_nf.stdout
    assert "OK dev_slice:" not in proc_nf.stdout


def test_taxi_purged_seasonal_splits_and_validation_data(tmp_path: Path):
    # Verify official seasonal schedule produces 5 seasonal folds x 15 snapshots + 10 disjoint dev snapshots.
    folds, dev_snaps = purged_seasonal_fold_snapshots(tmp_path / "missing_test.csv")
    assert len(folds) == 5
    assert all(len(snaps) == 15 for _, snaps in folds)
    assert len(dev_snaps) == 10
    all_fold_snaps = [s for _, snaps in folds for s in snaps]
    assert set(dev_snaps).isdisjoint(all_fold_snaps)
    # Dev block must sit outside every fold's +/- 14-day embargo window.
    for _, snaps in folds:
        lo = min(snaps) - EMBARGO_DAYS * DAY
        hi = max(snaps) + EMBARGO_DAYS * DAY
        assert all(s < lo or s > hi for s in dev_snaps)

    # Verify purged_multi_snapshot and ValidationData exclude [lo, hi] while keeping both sides.
    raw_trips, cutoffs = synthetic_trips(days=14, seed=42)
    trips = complete_trips(raw_trips)
    mid_snap = cutoffs[0] - 2 * DAY
    (p_start, p_end), train_df, val_df, targets = purged_multi_snapshot(trips, [mid_snap], embargo_days=2)
    assert len(val_df) == len(targets) > 0
    ts = train_df["TIMESTAMP"].to_numpy()
    ends = ts + train_df[TARGET].to_numpy()
    assert np.all((ends < p_start) | (ts > p_end))
    assert np.any(ends < p_start) and np.any(ts > p_end)
    assert set(val_df["TRIP_ID"]).isdisjoint(train_df["TRIP_ID"])

    prep = tmp_path / "purged_prep"
    prep.mkdir()
    trips.to_pickle(prep / "train.pkl")
    val_df.to_pickle(prep / "val_0.pkl")
    np.save(prep / "targets_0.npy", targets, allow_pickle=False)
    (prep / "metadata.json").write_text(json.dumps({
        "synthetic": False,
        "scheme": "purged_seasonal_5fold",
        "embargo_days": 2,
        "fold_names": ["fold0_test"],
        "cutoffs": [p_start],
        "fold_purge_windows": [[p_start, p_end]],
    }))
    vdata = ValidationData(prep)
    try:
        loaded_train = vdata.training(0)
        assert len(loaded_train) == len(train_df)
        assert set(loaded_train["TRIP_ID"]) == set(train_df["TRIP_ID"])
        assert vdata.fold_names == ["fold0_test"]
    finally:
        vdata.close()
