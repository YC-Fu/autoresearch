import json
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from autoresearch.config import load_model_spec, load_task_config
from autoresearch.db import Store
from autoresearch.main import run_campaign
from autoresearch.task import load_task
from scripts.analyze import analyze
from scripts.final_test import final_test
from tasks.prudential_life.evaluate import ValidationData, evaluate, qwk, smoke_test
from tasks.prudential_life.final_test import _fast_qwk_discrete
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


def test_prudential_task_and_model_profiles(tmp_path):
    cfg = load_task_config("prudential_life", tmp_path / ".env")
    assert cfg.task == "prudential_life"
    assert cfg.models.flash.model_id == "ninfer/Qwen4-35B-A3B-NVFP4"
    assert cfg.execution.prepared_dir == "data/prudential/prepared"
    assert cfg.execution.sample_dir == "data/prudential/sample"
    assert cfg.execution.timeout_s == 300
    assert cfg.search.stage1_margin == 0.08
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
        use_docker=False,
        docker_image="unused",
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
        assert 0.35 < report["primary_metric"] < 0.99
        assert len(report["fold_metrics"]) == 5
        assert set(report["slices"]) == {"BMI", "medical_keywords", "missing_fields", "Response"}
        assert set(report["slices"]["Response"]) == {str(c) for c in range(1, 9)}
        assert (tmp_path / "eval/oof_preds.npy").is_file()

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
        "last_round_diagnosis": "Initial",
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
    base_cfg = load_task_config("prudential_life", tmp_path / ".env")
    cfg = replace(
        base_cfg,
        search=replace(
            base_cfg.search,
            islands=2,
            num_samplers=2,
            num_evaluators=2,
            max_pending_jobs=2,
            max_evaluations=4,
            reset_every=0,
            routing_mode="flash_first",
        ),
        execution=replace(
            base_cfg.execution,
            adapter="mock",
            prepared_dir=str(data_dir),
            sample_dir=str(sample_dir),
        ),
    )
    run = tmp_path / "prudential-run"
    summary = run_campaign(cfg, run)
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
    assert single["rows"] == len(test)
    assert list(sub.columns) == ["Id", "Response"]
    assert sub["Id"].tolist() == test["Id"].tolist()
    assert sub["Response"].between(1, 8).all()
    assert np.issubdtype(sub["Response"].dtype, np.integer)

    ens = final_test(run, None, private_dir, ensemble=True)
    ens_sub = pd.read_csv(sub_path)
    assert ens["mode"] == "ensemble"
    assert ens["ensemble_oof_metric"] >= ens["single_winner_oof_metric"] - 1e-12
    assert pytest.approx(sum(m["weight"] for m in ens["members"]), abs=1e-4) == 1.0
    assert ens_sub["Response"].between(1, 8).all()

    report_dir = analyze([run])
    assert "验证指标为 QWK（越高越好）" in (report_dir / "summary.md").read_text()
