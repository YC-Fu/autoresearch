import json
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from autoresearch.agent_adapter import MockAgentAdapter
from autoresearch.config import build_config, load_model_spec, load_task_spec
from autoresearch.db import Store
from autoresearch.main import run_campaign
from autoresearch.task import CandidateError, load_task
from scripts.analyze import analyze
from scripts.final_test import final_test
from tasks.prudential_life.evaluate import (
    ValidationData,
    _evaluate_qwk_ensemble,
    ensemble_diagnostics,
    evaluate,
    nested_cv_qwk,
    ordinal_residuals,
    qwk,
    run_candidate,
    smoke_test,
)
from tasks.prudential_life.final_test import (
    _apply_thresholds,
    _fast_qwk_discrete,
    _fit_thresholds,
    _prep_sorted_prefix,
    _qwk_from_prefix,
    _select_qwk_ensemble,
)
from tasks.prudential_life.prepare_data import FEATURE_COLUMNS, TARGET, prepare


@pytest.fixture(scope="module")
def prudential_prepared(tmp_path_factory):
    root = tmp_path_factory.mktemp("prudential")
    data, sample, private = [root / name for name in ("prepared", "sample", "private_test")]
    prepare(Path("unused"), data, sample, private, synthetic=True)
    return data, sample, private


def test_qwk_and_fast_qwk_equivalence():
    rng = np.random.default_rng(7)
    y_true = rng.integers(1, 9, size=500)
    y_pred_cont = np.clip(y_true + rng.normal(0.0, 1.4, size=500), 1.0, 8.0)
    y_pred_disc = np.clip(np.rint(y_pred_cont), 1, 8).astype(np.int64)
    score = qwk(y_true, y_pred_cont)
    fast_score = _fast_qwk_discrete(y_true - 1, y_pred_disc - 1)
    assert score == pytest.approx(fast_score, abs=1e-12)
    assert qwk(np.array([8, 8, 8]), np.array([8.0, 8.0, 8.0])) == 1.0
    assert qwk(np.array([8, 8, 8]), np.array([1.0, 1.0, 1.0])) == 0.0
    with pytest.raises(ValueError, match="at least one"):
        qwk(np.array([]), np.array([]))

    # Prefix-sum QWK must match qwk() identically, including exact boundary ties.
    tied_preds = np.round(y_pred_cont * 2.0) / 2.0
    thresholds = np.array([1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5], dtype=np.float64)
    sp, cum, hist_t, n = _prep_sorted_prefix(tied_preds, y_true - 1)
    assert _qwk_from_prefix(sp, cum, hist_t, n, thresholds) == pytest.approx(
        qwk(y_true, _apply_thresholds(tied_preds, thresholds)), abs=1e-12
    )
    fitted_th, fitted_score = _fit_thresholds(y_pred_cont, y_true)
    assert fitted_score == pytest.approx(qwk(y_true, _apply_thresholds(y_pred_cont, fitted_th)), abs=1e-12)
    assert fitted_score >= score - 1e-12


def test_qwk_ensemble_selector_ignores_low_mse_weak_model():
    rng = np.random.default_rng(7)
    n = 15000
    n_folds = 5
    latent = rng.normal(0.0, 1.0, size=n)
    y_cont = np.clip(5.2 + 2.1 * latent + rng.normal(0.0, 1.3, size=n), 1.0, 8.0)
    y_true = np.clip(np.rint(y_cont), 1, 8).astype(np.int64)
    fold_ids = np.arange(n, dtype=np.int64) % n_folds
    mean_y = float(np.mean(y_true))

    # Two strong complementary QWK-calibrated models (slightly inflated spread -> higher MSE, high QWK).
    m0 = np.clip(mean_y + 2.4 * latent + rng.normal(0.0, 0.7, size=n), 1.0, 8.0)
    m1 = np.clip(mean_y + 2.4 * latent + rng.normal(0.0, 0.7, size=n), 1.0, 8.0)
    # Weak under-dispersed model shrunk toward mean_y: attracts ~15% MSE weight, hurts QWK.
    m_weak = np.clip(mean_y + 0.35 * (0.5 * (m0 + m1) - mean_y) + rng.normal(0.0, 1.2, size=n), 1.0, 8.0)

    oof_matrix = np.column_stack([m0, m1, m_weak])
    keep_idx, weights, ens_qwk, _, single_scores, _, best_single = _select_qwk_ensemble(
        oof_matrix, y_true, fold_ids, n_folds, min_weight=0.05,
    )
    assert single_scores[2] < min(single_scores[0], single_scores[1]) - 0.35
    assert set(keep_idx) == {0, 1}
    assert all(w >= 0.05 for w in weights)
    assert pytest.approx(float(weights.sum()), abs=1e-9) == 1.0
    assert ens_qwk > best_single + 0.01

    # Single-candidate edge case returns weight 1.0 cleanly.
    s_keep, s_weights, s_qwk, _, _, _, s_best = _select_qwk_ensemble(
        m0[:, None], y_true, fold_ids, n_folds, min_weight=0.05,
    )
    assert s_keep == [0]
    assert s_weights.tolist() == [1.0]
    assert s_qwk >= s_best - 1e-12

    # Clone-lock regression: 5 near-clones of m0 plus 1 slightly weaker orthogonal m1 (index 5).
    # Diversity-aware forward selection must admit m1 instead of filling all cap=5 slots with m0 clones.
    clones = [m0 + rng.normal(0.0, 0.03 * (k + 1), size=n) for k in range(4)]
    m_orth = np.clip(mean_y + 2.2 * latent + rng.normal(0.0, 0.85, size=n), 1.0, 8.0)
    clone_matrix = np.column_stack([m0, *clones, m_orth])
    c_keep, c_weights, c_qwk, _, _, _, c_best = _select_qwk_ensemble(
        clone_matrix, y_true, fold_ids, n_folds, min_weight=0.05, max_members=5,
    )
    assert 5 in c_keep
    assert c_qwk > c_best + 0.005
    assert pytest.approx(float(c_weights.sum()), abs=1e-9) == 1.0


def test_prudential_nested_cv_qwk_handles_uncalibrated_continuous_scores():
    rng = np.random.default_rng(11)
    n = 6000
    latent = rng.normal(0.0, 1.0, size=n)
    y_true = np.clip(np.rint(5.3 + 2.0 * latent + rng.normal(0.0, 0.9, size=n)), 1, 8).astype(np.int64)
    fold_ids = np.arange(n, dtype=np.int64) % 5
    # Raw continuous scores shifted/compressed into [-2, +2]: default rounding at 1.5..7.5 collapses QWK,
    # whereas leak-free outer nested-CV thresholds recover full ordinal ranking without discretizing OOF.
    raw_scores = 0.8 * latent + rng.normal(0.0, 0.25, size=n)
    raw_qwk = qwk(y_true, raw_scores)
    cal_qwk, fold_scores, oof_disc, thresholds = nested_cv_qwk(raw_scores, y_true, fold_ids, 5)
    assert raw_qwk < 0.25
    assert cal_qwk > 0.70
    assert len(fold_scores) == 5 and all(s > 0.65 for s in fold_scores)
    assert thresholds is not None and len(thresholds) == 7
    assert np.all(np.diff(thresholds) > 0)
    assert set(np.unique(oof_disc)).issubset(set(range(1, 9)))


def test_prudential_task_and_model_profiles():
    spec = load_task_spec("prudential_life")
    assert spec.task == "prudential_life"
    assert spec.prepared_dir == "data/prudential/prepared"
    assert spec.sample_dir == "data/prudential/sample"
    assert spec.timeout_s == 300
    assert spec.soft_runtime_s == 120
    assert spec.stage1_margin == 0.08
    assert spec.overfit_weight == 0.04
    assert spec.overfit_margin == 0.05
    ds = load_model_spec("deepseek_v4_flash")
    assert ds.model_id == "auto/deepseek-v4.1-flash"
    assert ds.reasoning_effort == "high"


def test_prudential_baseline_evaluate_and_check_script(tmp_path, prudential_prepared):
    data_dir, sample_dir, private_dir = prudential_prepared
    task = load_task("prudential_life")
    assert task.metric_name == "QWK"
    assert task.direction.value == "maximize"
    assert task.check_script_path is not None and task.check_script_path.is_file()

    train = pd.read_pickle(data_dir / "train.pkl")
    test = pd.read_pickle(private_dir / "test.pkl")
    assert list(train.columns) == [*FEATURE_COLUMNS, TARGET]
    assert list(test.columns) == FEATURE_COLUMNS
    assert not test["Id"].isin(train["Id"]).any()

    smoke_test(
        task.baseline_solution_path,
        sample_dir,
        timeout_s=60,
        scratch_dir=tmp_path / "smoke",
    )

    val_data = ValidationData(data_dir)
    try:
        report = evaluate(
            task.baseline_solution_path,
            val_data,
            tmp_path / "eval",
            timeout_s=120,
        )
        assert report["status"] == "evaluated"
        assert val_data._corpus is None
        assert 0.35 < report["primary_metric"] < 0.99
        assert len(report["fold_metrics"]) == 5
        assert set(report["slices"]) == {"BMI", "medical_keywords", "missing_fields", "Response"}
        assert set(report["slices"]["Response"]) == {str(c) for c in range(1, 9)}
        assert report["unique_pred_count"] > 8
        assert "raw_default_qwk" in report and "calibrated_thresholds" in report
        oof = np.load(tmp_path / "eval/oof_preds.npy", allow_pickle=False)
        assert np.unique(np.round(oof, 6)).size > 8

        pruned = evaluate(
            task.baseline_solution_path,
            val_data,
            tmp_path / "pruned",
            timeout_s=120,
            prune_stage1=lambda s: s < 0.99,
        )
        assert pruned["status"] == "stage1_pruned"
    finally:
        val_data.close()

    sandbox = tmp_path / "sandbox"
    (sandbox / "workspace").mkdir(parents=True)
    shutil.copytree(sample_dir, sandbox / "data_sample")
    shutil.copyfile(task.check_script_path, sandbox / "check_solution.py")
    shutil.copyfile(task.baseline_solution_path, sandbox / "workspace/solution.py")
    (sandbox / "workspace/hypothesis.json").write_text(json.dumps({
        "hypothesis": "Baseline check",
        "rationale": "Initial baseline contract verification",
        "axis": "baseline",
        "expected_slice_impact": "All slices",
    }))
    proc = subprocess.run(
        [sys.executable, "check_solution.py"],
        cwd=sandbox,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "OK contract:" in proc.stdout
    assert "OK dev_eval: QWK=" in proc.stdout
    assert "OK hypothesis:" in proc.stdout


def test_prudential_mock_campaign_and_final_exports(tmp_path, prudential_prepared):
    data_dir, sample_dir, private_dir = prudential_prepared
    task = load_task("prudential_life")
    cfg = build_config(
        task="prudential_life",
        model="qwen4_35b_a3b",
        director_model="deepseek_v4_flash",
        num_agents=2,
        num_evaluators=2,
        max_evaluations=4,
        prepared_dir=str(data_dir),
        sample_dir=str(sample_dir),
        env_path=tmp_path / ".env",
    )
    run = tmp_path / "prudential-run"
    summary = run_campaign(cfg, run, adapter=MockAgentAdapter(task.mock_proposal))
    assert summary["completed"] == 4
    assert summary["task"] == "prudential_life"
    assert summary["metric_name"] == "QWK"
    assert summary["direction"] == "maximize"
    assert summary["winner_metric"] >= summary["baseline_metric"]

    with Store(run / "state.db").connection() as conn:
        statuses = {row["status"] for row in conn.execute("SELECT status FROM jobs")}
        assert "evaluated" in statuses

    single = final_test(run, None, private_dir)
    sub_path = run / "final_eval/submission.csv"
    sub = pd.read_csv(sub_path)
    test = pd.read_pickle(private_dir / "test.pkl")
    assert single["mode"] == "single"
    assert single["bagging_folds"] == 5
    assert single["rows"] == len(test)
    assert list(sub.columns) == ["Id", "Response"]
    assert sub["Id"].tolist() == test["Id"].tolist()
    assert sub["Response"].between(1, 8).all()
    assert np.issubdtype(sub["Response"].dtype, np.integer)

    ens = final_test(run, None, private_dir, ensemble=True)
    ens_sub = pd.read_csv(sub_path)
    assert ens["mode"] == "ensemble"
    assert ens["bagging_folds"] == 5
    assert all("branch" in m for m in ens["members"])
    assert ens["ensemble_oof_metric"] >= ens["single_winner_oof_metric"] - 1e-12
    assert pytest.approx(sum(m["weight"] for m in ens["members"]), abs=1e-4) == 1.0
    assert ens_sub["Response"].between(1, 8).all()

    report_dir = analyze([run])
    assert (report_dir / "branch_evolution.png").is_file()
    assert "验证指标为 QWK（越高越好）" in (report_dir / "summary.md").read_text()


def test_prudential_oom_protection_and_sigkill_diagnosis(tmp_path, prudential_prepared):
    _, sample_dir, _ = prudential_prepared
    train = pd.read_pickle(sample_dir / "train.pkl")
    val = pd.read_pickle(sample_dir / "val.pkl")

    check_oom = tmp_path / "check_oom.py"
    check_oom.write_text(
        "from pathlib import Path\n"
        "import numpy as np\n"
        "def fit_and_predict(train_df, val_df, test_df=None):\n"
        "    adj = int(Path('/proc/self/oom_score_adj').read_text().strip())\n"
        "    assert adj == 1000, f'expected oom_score_adj=1000, got {adj}'\n"
        "    return np.full(len(val_df), 5.0), None\n"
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


def test_prudential_scale_invariant_ensemble_and_diagnostics(prudential_prepared):
    data_dir, _, _ = prudential_prepared
    val_data = ValidationData(data_dir)
    try:
        y_true = val_data.targets().astype(np.int64)
        fold_ids = np.concatenate([
            np.full(len(t), idx, dtype=np.int64) for idx, (_, t) in enumerate(val_data.folds)
        ])
        rng = np.random.default_rng(19)
        latent = (y_true - np.mean(y_true)) / np.std(y_true)
        base0 = 4.5 + 1.8 * latent + rng.normal(0.0, 0.7, size=len(y_true))
        base1 = 4.5 + 1.8 * latent + rng.normal(0.0, 0.7, size=len(y_true))

        # Arbitrary affine warps on continuous predictions must yield identical ensemble QWK and weights.
        warped0 = 0.1 * base0 - 10.0
        warped1 = 50.0 * base1 + 100.0
        res_raw = _evaluate_qwk_ensemble(
            y_true, fold_ids, len(val_data.folds),
            [{"program_id": 1, "oof": base0}, {"program_id": 2, "oof": base1}],
        )
        res_warped = _evaluate_qwk_ensemble(
            y_true, fold_ids, len(val_data.folds),
            [{"program_id": 1, "oof": warped0}, {"program_id": 2, "oof": warped1}],
        )
        assert res_raw.ensemble_metric == pytest.approx(res_warped.ensemble_metric, abs=1e-4)
        assert set(res_warped.weights) == {1, 2}
        assert res_warped.extra["standardized"] is True
        assert res_warped.gain > 0.0
        assert all(v >= 0.0 for v in res_warped.loo_drops.values())

        # ordinal_residuals handles out-of-range continuous scores without collapsing them to 1.0 or 8.0.
        res_vec = ordinal_residuals(y_true, warped0)
        assert np.std(res_vec) > 0.1 and np.unique(np.round(res_vec, 4)).size > 10

        diag = ensemble_diagnostics(val_data, res_warped.blended_oof)
        assert diag["primary_metric"] == pytest.approx(res_warped.ensemble_metric, abs=1e-6)
        assert set(diag["slices"]) == {"BMI", "medical_keywords", "missing_fields", "Response"}
    finally:
        val_data.close()
