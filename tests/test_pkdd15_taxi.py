import json

import numpy as np
import pandas as pd
import pytest

from autoresearch.task import CandidateError, IntegrityError, load_task, task_hashes, verify_task_hashes
from tasks.pkdd15_taxi.evaluate import ValidationData, evaluate, rmsle, run_candidate
from tasks.pkdd15_taxi.prepare_data import TARGET, elapsed_time, historical_cutoffs, read_trips


GOOD = """
import atexit

import numpy as np

atexit.register(lambda: print("candidate has shut down"))

def fit_and_predict(train_df, val_df, test_df=None):
    assert 'TRAVEL_TIME' in train_df
    assert 'TRAVEL_TIME' not in val_df
    assert test_df is None or 'TRAVEL_TIME' not in test_df
    return np.full(len(val_df), 400.0), None if test_df is None else np.full(len(test_df), 400.0)
"""


def test_synthetic_truncation_and_private_separation(prepared):
    prepared_dir, sample_dir, private_dir = prepared
    data = ValidationData(prepared_dir)
    assert len(data.folds) == len(set(data.cutoffs)) == 5
    seen = set()
    for index, (val, targets) in enumerate(data.folds):
        train = data.training(index)
        cutoff = data.cutoffs[index]
        assert TARGET not in val and TARGET in train
        assert set(train["TRIP_ID"]).isdisjoint(val["TRIP_ID"])
        assert seen.isdisjoint(val["TRIP_ID"])
        seen.update(val["TRIP_ID"])
        assert (elapsed_time(val) < targets).all()
        last_point = val["TIMESTAMP"] + elapsed_time(val)
        assert ((last_point <= cutoff) & (cutoff - last_point < 15)).all()
        assert (train["TIMESTAMP"] + train[TARGET] < cutoff).all()
    assert {path.name for path in sample_dir.iterdir()} == {
        "train.pkl", "val.pkl", "dev_train.pkl", "dev_val.pkl", "dev_targets.npy"
    }
    assert TARGET not in pd.read_pickle(sample_dir / "val.pkl")
    dev_val = pd.read_pickle(sample_dir / "dev_val.pkl")
    dev_targets = np.load(sample_dir / "dev_targets.npy", allow_pickle=False)
    assert TARGET not in dev_val and len(dev_val) == len(dev_targets) > 0
    assert seen.isdisjoint(dev_val["TRIP_ID"])
    private = pd.read_pickle(private_dir / "test.pkl")
    assert TARGET not in private
    assert seen.isdisjoint(private["TRIP_ID"])
    assert set(dev_val["TRIP_ID"]).isdisjoint(private["TRIP_ID"])
    assert set(data.corpus["TRIP_ID"]).isdisjoint(private["TRIP_ID"])
    assert (elapsed_time(private) < np.load(private_dir / "targets.npy")).all()
    assert not (prepared_dir / "private_test").exists()


def test_official_csv_schema_and_cutoffs(prepared, tmp_path):
    data = ValidationData(prepared[0])
    row = data.folds[0][0].iloc[[0]].copy()
    parts = []
    for index in range(5):
        part = row.copy()
        part["TRIP_ID"] = f"test-{index}"
        part["TIMESTAMP"] += index * 86_400
        part["POLYLINE"] = part["POLYLINE"].map(lambda points: json.dumps(points.tolist()))
        parts.append(part)
    path = tmp_path / "test.csv"
    pd.concat(parts).to_csv(path, index=False)
    parsed = read_trips(path)
    assert len(parsed) == 5
    assert TARGET not in parsed
    assert len(historical_cutoffs(data.corpus, path)) == 5


def test_rmsle_and_task_tampering(tmp_path):
    assert rmsle(np.array([0, 3]), np.array([1, 7])) == pytest.approx(np.log(2))
    path = tmp_path / "evaluate.py"
    path.write_text("a = 1\n")
    hashes = task_hashes(tmp_path)
    verify_task_hashes(tmp_path, hashes)
    path.write_text("a = 2\n")
    with pytest.raises(IntegrityError, match="evaluate.py"):
        verify_task_hashes(tmp_path, hashes)
    task = load_task("pkdd15_taxi")
    assert {"program.md", "baseline/solution.py", "worker.py", "check_solution.py"} <= task.hashes.keys()
    assert task.check_script_path is not None and task.check_script_path.name == "check_solution.py"
    with pytest.raises(IntegrityError, match="program.md"):
        load_task(task.name, expected_hashes={**task.hashes, "program.md": "invalid"})


def test_cascade_and_diagnostics(prepared, tmp_path):
    data = ValidationData(prepared[0])
    source = tmp_path / "solution.py"
    source.write_text(GOOD)
    pruned_dir = tmp_path / "pruned"
    pruned = evaluate(source, data, pruned_dir, timeout_s=45, prune_stage1=lambda score: score > 0.0)
    assert pruned["status"] == "stage1_pruned"
    assert pruned["stage1_metric"] > 0 and pruned["peak_rss_kib"] > 0
    assert not list(pruned_dir.iterdir())
    parent = evaluate(source, data, tmp_path / "parent", timeout_s=45)
    source.write_text(GOOD.replace("400.0", "700.0"))
    output = tmp_path / "child"
    child = evaluate(source, data, output, timeout_s=45, parent=parent)
    assert child["status"] == "evaluated"
    assert len(child["fold_metrics"]) == 5
    assert child["fold_std"] == pytest.approx(np.std(child["fold_metrics"]))
    assert child["overfit_gap"] == pytest.approx(child["primary_metric"] - child["train_metric"])
    predictions = np.load(output / "oof_preds.npy")
    assert child["primary_metric"] == pytest.approx(rmsle(data.targets(), predictions))
    assert set(child["slices"]) == {"CALL_TYPE", "prefix_length", "TRAVEL_TIME"}
    for axis, slices in child["slices"].items():
        assert sum(item["count"] for item in slices.values()) == len(predictions)
        for name, entry in slices.items():
            if entry["count"]:
                assert entry["delta_vs_parent"] == pytest.approx(entry["rmsle"] - parent["slices"][axis][name]["rmsle"])
    assert parent["lower_bound_violations"]["count"] > 0
    assert json.loads((output / "diagnostics.json").read_text())["slices"] == child["slices"]


@pytest.mark.parametrize("prediction", ["np.nan", "np.inf", "-1", "wrong_length"])
def test_invalid_predictions_fail(tmp_path, prepared, prediction):
    source = tmp_path / "solution.py"
    code = GOOD.replace("400.0", prediction) if prediction != "wrong_length" else GOOD.replace("len(val_df)", "len(val_df) + 1")
    source.write_text(code)
    train = pd.read_pickle(prepared[1] / "train.pkl")
    val = pd.read_pickle(prepared[1] / "val.pkl")
    with pytest.raises(CandidateError, match="Predictions must|one-dimensional"):
        run_candidate(source, train, val, None, timeout_s=30, scratch_dir=tmp_path)


def test_candidate_timeout(tmp_path, prepared):
    source = tmp_path / "solution.py"
    source.write_text("import time\ntime.sleep(10)\n")
    train = pd.read_pickle(prepared[1] / "train.pkl")
    val = pd.read_pickle(prepared[1] / "val.pkl")
    with pytest.raises(CandidateError, match="wall-clock timeout"):
        run_candidate(source, train, val, None, timeout_s=0.5, scratch_dir=tmp_path)
    assert not list(tmp_path.glob("candidate-*"))


def test_validation_data_fold_pickle_cache_and_cleanup(tmp_path, prepared):
    data = ValidationData(prepared[0])
    path0, probe0, targets0 = data.fold_inputs(0)
    assert path0.is_file()
    assert (path0.stat().st_mode & 0o777) == 0o444
    path0_again, probe0_again, targets0_again = data.fold_inputs(0)
    assert path0_again == path0
    assert np.array_equal(targets0, targets0_again)
    assert len(probe0) == len(probe0_again) > 0
    # Once all folds are materialized on disk, the full training corpus is released from RAM.
    for fold in range(1, len(data.folds)):
        data.fold_inputs(fold)
    assert data._corpus is None
    assert len(data.training(0)) > 0
    cache_dir = path0.parent
    data.close()
    assert not cache_dir.exists()
    assert data._corpus is None


def test_candidate_oom_protection_and_sigkill_diagnosis(tmp_path, prepared):
    train = pd.read_pickle(prepared[1] / "train.pkl")
    val = pd.read_pickle(prepared[1] / "val.pkl")

    check_oom = tmp_path / "check_oom.py"
    check_oom.write_text(
        "from pathlib import Path\n"
        "import numpy as np\n"
        "def fit_and_predict(train_df, val_df, test_df=None):\n"
        "    adj = int(Path('/proc/self/oom_score_adj').read_text().strip())\n"
        "    assert adj == 1000, f'expected oom_score_adj=1000, got {adj}'\n"
        "    return np.full(len(val_df), 400.0), None\n"
    )
    preds, _, _ = run_candidate(check_oom, train, val, None, timeout_s=30, scratch_dir=tmp_path)
    assert len(preds) == len(val)

    sigkill_sol = tmp_path / "sigkill.py"
    sigkill_sol.write_text(
        "import os, signal\n"
        "def fit_and_predict(train_df, val_df, test_df=None):\n"
        "    os.kill(os.getpid(), signal.SIGKILL)\n"
    )
    with pytest.raises(CandidateError, match="SIGKILL, likely OOM"):
        run_candidate(sigkill_sol, train, val, None, timeout_s=30, scratch_dir=tmp_path)


def test_taxi_evaluate_ensemble_and_diagnostics(prepared):
    from tasks.pkdd15_taxi.evaluate import ensemble_diagnostics, evaluate_ensemble

    data = ValidationData(prepared[0])
    try:
        targets = data.targets()
        log_t = np.log1p(targets)
        rng = np.random.default_rng(42)
        p0 = np.expm1(np.clip(log_t + rng.normal(0.0, 0.35, size=len(targets)), 0.0, 12.0))
        p1 = np.expm1(np.clip(log_t + rng.normal(0.0, 0.35, size=len(targets)), 0.0, 12.0))
        ens = evaluate_ensemble(data, [{"program_id": 10, "oof": p0}, {"program_id": 20, "oof": p1}])
        assert set(ens.weights) == {10, 20}
        assert ens.ensemble_metric < ens.best_single_metric - 0.05
        assert ens.gain > 0.05
        assert ens.loo_drops[10] > 0.02 and ens.loo_drops[20] > 0.02
        assert "nested_cv_metric" in ens.extra
        assert len(ens.pairwise_corr) == 1
        diag = ensemble_diagnostics(data, ens.blended_oof)
        assert diag["primary_metric"] == pytest.approx(ens.ensemble_metric, abs=1e-6)
        assert set(diag["slices"]) == {"CALL_TYPE", "prefix_length", "TRAVEL_TIME"}
    finally:
        data.close()
