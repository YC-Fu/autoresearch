"""Prudential Life v5 tests: 1D/2D outputs, nested-CV Ridge Stacking, check_solution, EDA, and GPU."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tasks.prudential_life.evaluate import (
    ValidationData,
    evaluate,
    evaluate_ensemble,
    generate_eda,
    run_candidate,
)
from tasks.prudential_life.final_test import final_test, final_test_ensemble
from tasks.prudential_life.prepare_data import prepare


@pytest.fixture(scope="module")
def prudential_env(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("prudential_v5")
    prepared = root / "prepared"
    sample = root / "sample"
    private = root / "private_test"
    prepare(root / "raw", prepared, sample, private, synthetic=True)
    return {"root": root, "prepared": prepared, "sample": sample, "private": private}


def _write_solution(path: Path, body: str) -> Path:
    path.write_text(body)
    return path


def test_prudential_1d_and_2d_outputs_and_stacking(prudential_env: dict[str, Path], tmp_path: Path):
    data = ValidationData(prudential_env["prepared"])
    try:
        # 1) 1D continuous output
        sol_1d = _write_solution(tmp_path / "sol_1d.py", """
import numpy as np
def fit_and_predict(train_df, val_df, test_df=None):
    mean_y = float(train_df["Response"].mean())
    bmi = val_df["BMI"].fillna(0.5).to_numpy(dtype=np.float64)
    val_preds = np.clip(mean_y - 2.0 * (bmi - 0.5), 1.0, 8.0)
    if test_df is None:
        return val_preds, None
    tbmi = test_df["BMI"].fillna(0.5).to_numpy(dtype=np.float64)
    return val_preds, np.clip(mean_y - 2.0 * (tbmi - 0.5), 1.0, 8.0)
""")
        out_1d = tmp_path / "out_1d"
        res_1d = evaluate(sol_1d, data, out_1d, timeout_s=30.0, num_threads=2)
        assert res_1d["status"] == "evaluated"
        assert res_1d["pred_dim"] == 1
        assert (out_1d / "oof_preds.npy").is_file()
        assert not (out_1d / "oof_proba.npy").exists()

        # 2) 2D (N, 8) class probabilities
        sol_8 = _write_solution(tmp_path / "sol_8.py", """
import numpy as np
def _proba(df):
    n = len(df)
    p = np.full((n, 8), 0.05, dtype=np.float64)
    age = df["Ins_Age"].fillna(0.5).to_numpy(dtype=np.float64)
    p[:, 7] += np.clip(0.6 * (1.0 - age), 0.05, 0.6)
    p[:, 0] += np.clip(0.6 * age, 0.05, 0.6)
    return p / p.sum(axis=1, keepdims=True)
def fit_and_predict(train_df, val_df, test_df=None):
    return _proba(val_df), (_proba(test_df) if test_df is not None else None)
""")
        out_8 = tmp_path / "out_8"
        res_8 = evaluate(sol_8, data, out_8, timeout_s=30.0, num_threads=2)
        assert res_8["status"] == "evaluated"
        assert res_8["pred_dim"] == 8
        assert (out_8 / "oof_proba.npy").is_file()
        assert np.load(out_8 / "oof_proba.npy").shape == (len(data.targets()), 8)

        # 3) 2D (N, 7) ordinal cumulative probabilities
        sol_7 = _write_solution(tmp_path / "sol_7.py", """
import numpy as np
def _ord(df):
    bmi = df["BMI"].fillna(0.5).to_numpy(dtype=np.float64)[:, None]
    cuts = np.linspace(0.2, 0.8, 7)[None, :]
    return np.clip(1.0 - (bmi - 0.3) - 0.5 * cuts, 0.05, 0.95)
def fit_and_predict(train_df, val_df, test_df=None):
    return _ord(val_df), (_ord(test_df) if test_df is not None else None)
""")
        out_7 = tmp_path / "out_7"
        res_7 = evaluate(sol_7, data, out_7, timeout_s=30.0, num_threads=2)
        assert res_7["status"] == "evaluated"
        assert res_7["pred_dim"] == 7
        assert np.load(out_7 / "oof_proba.npy").shape == (len(data.targets()), 7)

        # Ensemble evaluation with 1D + 2D proba candidates
        ens = evaluate_ensemble(data, [
            {"program_id": 1, "oof": np.load(out_1d / "oof_preds.npy"), "oof_proba": None},
            {"program_id": 2, "oof": np.load(out_8 / "oof_preds.npy"), "oof_proba": np.load(out_8 / "oof_proba.npy")},
            {"program_id": 3, "oof": np.load(out_7 / "oof_preds.npy"), "oof_proba": np.load(out_7 / "oof_proba.npy")},
        ])
        assert ens.extra["method"] in {"single", "linear_blend", "ridge_stacking"}
        assert np.isfinite(ens.ensemble_metric)

        # Domain EDA
        eda_md = generate_eda(data, res_1d)
        assert "Domain EDA (Prudential Life Insurance)" in eda_md

        # Final test single & ensemble
        ft_single = final_test(
            sol_8, prudential_env["prepared"], tmp_path / "ft_single",
            raw_dir=tmp_path, private_dir=prudential_env["private"],
            timeout_s=30.0, oof_path=out_8 / "oof_preds.npy", num_threads=2,
        )
        assert "primary_metric" in ft_single
        assert (tmp_path / "ft_single" / "submission.csv").is_file()

        ft_ens = final_test_ensemble(
            [
                {"program_id": 1, "branch": "b1", "solution_path": sol_1d, "oof_path": out_1d / "oof_preds.npy", "oof_proba_path": None},
                {"program_id": 2, "branch": "b2", "solution_path": sol_8, "oof_path": out_8 / "oof_preds.npy", "oof_proba_path": out_8 / "oof_proba.npy"},
                {"program_id": 3, "branch": "b3", "solution_path": sol_7, "oof_path": out_7 / "oof_preds.npy", "oof_proba_path": out_7 / "oof_proba.npy"},
            ],
            prudential_env["prepared"], tmp_path / "ft_ens",
            raw_dir=tmp_path, private_dir=prudential_env["private"],
            timeout_s=30.0, num_threads=2,
        )
        assert ft_ens["ensemble_method"] in {"single", "linear_blend", "ridge_stacking"}
        assert (tmp_path / "ft_ens" / "submission.csv").is_file()
    finally:
        data.close()


def test_prudential_check_solution_normal_and_no_feedback(prudential_env: dict[str, Path], tmp_path: Path):
    sb = tmp_path / "sb"
    (sb / "workspace").mkdir(parents=True)
    os.symlink(prudential_env["sample"], sb / "data_sample")
    check_script = Path("tasks/prudential_life/check_solution.py").resolve()
    (sb / "check_solution.py").write_text(check_script.read_text())
    (sb / "workspace" / "solution.py").write_text(
        Path("tasks/prudential_life/baseline/solution.py").read_text()
    )
    (sb / "workspace" / "hypothesis.json").write_text(json.dumps({
        "hypothesis": "Baseline check",
        "rationale": "Verify sandbox",
        "axis": "baseline",
        "expected_slice_impact": "None",
        "changes": ["Baseline"],
    }))
    (sb / "parent_dev_ref.json").write_text(json.dumps({"parent_id": 1, "parent_dev_metric": 0.45}))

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


def test_prudential_isolated_gpu_execution(prudential_env: dict[str, Path], tmp_path: Path):
    import torch
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU not available")
    sol_gpu = _write_solution(tmp_path / "sol_gpu.py", """
import numpy as np
import torch
def fit_and_predict(train_df, val_df, test_df=None):
    assert torch.cuda.is_available(), "CUDA must be available in isolated worker"
    x = torch.tensor(val_df["BMI"].fillna(0.5).to_numpy(dtype=np.float32), device="cuda").unsqueeze(1)
    layer = torch.nn.Linear(1, 1).cuda()
    out = layer(x).squeeze(1)
    out.sum().backward()
    preds = np.clip(out.detach().cpu().numpy().astype(np.float64) + 5.0, 1.0, 8.0)
    return preds, (preds.copy() if test_df is not None else None)
""")
    data = ValidationData(prudential_env["prepared"])
    try:
        train_path, _, _ = data.fold_inputs(0)
        val_df, _ = data.folds[0]
        val_preds, _, rss = run_candidate(
            sol_gpu, None, val_df, None,
            timeout_s=45.0, scratch_dir=tmp_path, train_path=train_path,
            num_threads=2, gpu_mem_fraction=0.2,
        )
        assert val_preds.shape == (len(val_df),)
        assert rss > 0
    finally:
        data.close()
