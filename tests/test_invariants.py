"""Systemic architecture invariant contract tests."""

from __future__ import annotations

import inspect
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from autoresearch.advisor import (
    ADVISOR_SYSTEM_PROMPT,
    _normalize_family,
    apply_advisor_decision,
    build_advisor_prompt,
    detect_advisor_trigger,
    parse_advisor_json,
)
from autoresearch.config import (
    DEFAULT_ENSEMBLE_CORR_THRESHOLD,
    DEFAULT_ENSEMBLE_MAX_MEMBERS,
    DEFAULT_ENSEMBLE_MAX_POOL,
    DEFAULT_ENSEMBLE_MIN_WEIGHT,
    ModelSpec,
    SearchConfig,
    build_config,
)
from autoresearch.db import Store
from autoresearch.sandbox import capture_sandbox, create_sandbox
from autoresearch.stacking import greedy_select_ridge_stacking
from autoresearch.task import EnsembleResult, default_evaluate_ensemble, evaluate_task_ensemble, load_task
from tasks.pkdd15_taxi.evaluate import evaluate_ensemble as taxi_eval_ens
from tasks.pkdd15_taxi.final_test import final_test as taxi_final_test
from tasks.pkdd15_taxi.final_test import final_test_ensemble as taxi_final_test_ens
from tasks.pkdd15_taxi.prepare_data import prepare as prepare_taxi
from tasks.prudential_life.evaluate import evaluate_ensemble as prud_eval_ens
from tasks.prudential_life.final_test import final_test_ensemble as prud_final_test_ens
from tasks.prudential_life.prepare_data import prepare as prepare_prud


def _mock_model() -> ModelSpec:
    return ModelSpec(
        provider="mock",
        base_url_env="MOCK_BASE_URL",
        api_key_env="MOCK_API_KEY",
        model_id="mock-model",
        reasoning_effort="medium",
        timeout_s=60,
    )


def test_normalize_family_token_exact_no_substring_collisions(tmp_path: Path):
    # Distinct nonparametric / kernel / spline / local families must never collide with neural/tree aliases.
    assert _normalize_family("knn") == "knn"
    assert _normalize_family("k_nearest_neighbors") == "k-nearest-neighbors"
    assert _normalize_family("kernel_ridge") == "kernel-ridge"
    assert _normalize_family("gam") == "gam"
    assert _normalize_family("gaussian_process") == "gaussian-process"
    assert _normalize_family("cat_local") == "cat-local"
    assert _normalize_family("surface_spline") == "surface-spline"
    assert _normalize_family("nonparametric_local") == "nonparametric-local"

    # Standard aliases and framework-prefixed compounds still canonicalize properly.
    assert _normalize_family("lgb") == "lightgbm"
    assert _normalize_family("lgbm-ordinal") == "lightgbm"
    assert _normalize_family("xgb_hist") == "xgboost"
    assert _normalize_family("cb") == "catboost"
    assert _normalize_family("catboost") == "catboost"
    assert _normalize_family("pytorch_mlp") == "pytorch"
    assert _normalize_family("torch_gru") == "pytorch"
    assert _normalize_family("nn") == "pytorch"
    assert _normalize_family("ridge") == "linear"
    assert _normalize_family("random_forest") == "trees"

    # Opening portfolio with both pytorch and knn must keep BOTH branches active.
    task = load_task("prudential_life")
    cfg = build_config(
        task="prudential_life",
        model=_mock_model(),
        num_agents=2,
        num_evaluators=2,
        max_active_branches=4,
    )
    store = Store(tmp_path / "state.db")
    store.initialize(task="prudential_life", metric_name="QWK", direction="maximize")
    store.register_baseline(
        {"primary_metric": 0.55, "mean_metric": 0.55, "fold_std": 0.01, "overfit_gap": 0.02},
        0.55,
    )
    parsed = parse_advisor_json(json.dumps({
        "assessment": "Four complementary paradigms",
        "global_lessons": [],
        "retire_branches": [],
        "branches": [
            {"name": "lgbm-track", "family": "lightgbm", "strategy": "GBDT", "priority": 3},
            {"name": "nn-track", "family": "pytorch_mlp", "strategy": "Neural", "priority": 2},
            {"name": "knn-track", "family": "knn", "strategy": "Local KNN", "priority": 2},
            {"name": "kr-track", "family": "kernel_ridge", "strategy": "Kernel Ridge", "priority": 1},
        ],
    }))
    active_names = apply_advisor_decision(store, cfg, task, parsed, trigger="opening", advisory_id=None)
    assert set(active_names) == {"lgbm-track", "nn-track", "knn-track", "kr-track"}


def test_core_engine_is_task_agnostic(tmp_path: Path):
    src_root = Path("src/autoresearch")
    forbidden_literals = ("pkdd15_taxi", "prudential_life", "TRAVEL_TIME", "Response")
    for py_file in sorted(src_root.glob("*.py")):
        text = py_file.read_text(encoding="utf-8")
        for token in forbidden_literals:
            assert token not in text, f"Task-specific literal {token!r} found in {py_file}"

    # System prompt and opening prompt must not hard-anchor the 4-library list.
    assert "LightGBM, XGBoost, CatBoost, PyTorch" not in ADVISOR_SYSTEM_PROMPT
    task = load_task("prudential_life")
    cfg = build_config(task="prudential_life", model=_mock_model(), num_agents=2, num_evaluators=2)
    store = Store(tmp_path / "state.db")
    store.initialize(task="prudential_life", metric_name="QWK", direction="maximize")
    store.register_baseline(
        {"primary_metric": 0.55, "mean_metric": 0.55, "fold_std": 0.01, "overfit_gap": 0.02},
        0.55,
    )
    (tmp_path / "baseline").mkdir()
    (tmp_path / "baseline" / "solution.py").write_text("# baseline\n")
    opening_prompt = build_advisor_prompt(store, cfg, task, None, "opening")
    assert "LightGBM, XGBoost, CatBoost, PyTorch" not in opening_prompt


def test_sandbox_capture_ignores_runtime_artifacts_and_enforces_integrity(tmp_path: Path):
    sample_dir = tmp_path / "sample"
    sample_dir.mkdir()
    (sample_dir / "train.pkl").write_bytes(b"stub")
    program_md = tmp_path / "program.md"
    program_md.write_text("# Program\n")
    parent_sol = tmp_path / "parent.py"
    parent_sol.write_text("x = 1\n")

    sandbox = tmp_path / "sb"
    frozen = create_sandbox(sandbox, parent_sol, "# Brief\n", sample_dir, program_md)
    (sandbox / "workspace" / "solution.py").write_text("x = 2\n")
    (sandbox / "workspace" / "hypothesis.json").write_text(json.dumps({
        "hypothesis": "Test runtime artifact tolerance",
        "rationale": "CatBoost and PyTorch Lightning write runtime dirs",
        "axis": "model",
        "expected_slice_impact": "None",
        "changes": ["Test"],
    }))

    # Runtime scratch/cache directories outside workspace must not break capture.
    (sandbox / "catboost_info").mkdir()
    (sandbox / "catboost_info" / "learn_error.tsv").write_text("0\t0.5\n")
    (sandbox / "lightning_logs" / "version_0").mkdir(parents=True)
    (sandbox / "lightning_logs" / "version_0" / "metrics.csv").write_text("epoch,loss\n0,0.4\n")
    (sandbox / ".cache" / "torch").mkdir(parents=True)
    (sandbox / ".cache" / "torch" / "tmp.bin").write_bytes(b"abc")

    captured = capture_sandbox(sandbox, parent_sol, frozen, tmp_path / "out_ok")
    assert captured["axis"] == "model"

    # Extra .py file inside workspace must fail capture.
    helper = sandbox / "workspace" / "helper.py"
    helper.write_text("y = 3\n")
    with pytest.raises(ValueError, match="Unexpected Python module"):
        capture_sandbox(sandbox, parent_sol, frozen, tmp_path / "out_extra_py")
    helper.unlink()

    # Symlink inside workspace must fail capture.
    link = sandbox / "workspace" / "leak_link"
    os.symlink(parent_sol, link)
    with pytest.raises(ValueError, match="Symbolic link"):
        capture_sandbox(sandbox, parent_sol, frozen, tmp_path / "out_symlink")
    link.unlink()

    # Mutating a frozen read-only file must fail capture.
    (sandbox / "program.md").chmod(0o644)
    (sandbox / "program.md").write_text("# Tampered\n")
    with pytest.raises(ValueError, match="read-only input was changed"):
        capture_sandbox(sandbox, parent_sol, frozen, tmp_path / "out_tampered")


def test_check_solution_isolates_cwd_artifacts_both_tasks(tmp_path: Path):
    # 1) Taxi check_solution isolates CWD so library artifacts never land in sandbox root.
    taxi_root = tmp_path / "taxi"
    prepare_taxi(taxi_root / "raw", taxi_root / "prepared", taxi_root / "sample", taxi_root / "private", synthetic=True)
    taxi_sb = tmp_path / "taxi_sb"
    taxi_base = Path("tasks/pkdd15_taxi/baseline/solution.py").resolve()
    taxi_frozen = create_sandbox(
        taxi_sb,
        taxi_base,
        "# Brief\n",
        taxi_root / "sample",
        Path("tasks/pkdd15_taxi/program.md").resolve(),
        check_script_path=Path("tasks/pkdd15_taxi/check_solution.py").resolve(),
    )
    dirty_taxi_code = (
        taxi_base.read_text(encoding="utf-8")
        + "\nfrom pathlib import Path as _Path\n_orig_fp = fit_and_predict\n"
        + "def fit_and_predict(train_df, val_df, test_df=None):\n"
        + "    _Path('catboost_info').mkdir(exist_ok=True)\n"
        + "    _Path('catboost_info/log.txt').write_text('dirty')\n"
        + "    return _orig_fp(train_df, val_df, test_df)\n"
    )
    (taxi_sb / "workspace" / "solution.py").write_text(dirty_taxi_code, encoding="utf-8")
    (taxi_sb / "workspace" / "hypothesis.json").write_text(json.dumps({
        "hypothesis": "Artifact test",
        "rationale": "Verify isolated cwd",
        "axis": "model",
        "expected_slice_impact": "None",
        "changes": ["Create catboost_info in cwd"],
    }))
    proc = subprocess.run([sys.executable, "check_solution.py"], cwd=taxi_sb, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert not (taxi_sb / "catboost_info").exists()
    capture_sandbox(taxi_sb, taxi_base, taxi_frozen, tmp_path / "taxi_captured")

    # 2) Prudential check_solution isolates CWD as well.
    prud_root = tmp_path / "prud"
    prepare_prud(prud_root / "raw", prud_root / "prepared", prud_root / "sample", prud_root / "private", synthetic=True)
    prud_sb = tmp_path / "prud_sb"
    prud_base = Path("tasks/prudential_life/baseline/solution.py").resolve()
    prud_frozen = create_sandbox(
        prud_sb,
        prud_base,
        "# Brief\n",
        prud_root / "sample",
        Path("tasks/prudential_life/program.md").resolve(),
        check_script_path=Path("tasks/prudential_life/check_solution.py").resolve(),
    )
    dirty_prud_code = (
        prud_base.read_text(encoding="utf-8")
        + "\nfrom pathlib import Path as _Path\n_orig_fp = fit_and_predict\n"
        + "def fit_and_predict(train_df, val_df, test_df=None):\n"
        + "    _Path('lightning_logs').mkdir(exist_ok=True)\n"
        + "    _Path('lightning_logs/metrics.csv').write_text('dirty')\n"
        + "    return _orig_fp(train_df, val_df, test_df)\n"
    )
    (prud_sb / "workspace" / "solution.py").write_text(dirty_prud_code, encoding="utf-8")
    (prud_sb / "workspace" / "hypothesis.json").write_text(json.dumps({
        "hypothesis": "Artifact test",
        "rationale": "Verify isolated cwd",
        "axis": "model",
        "expected_slice_impact": "None",
        "changes": ["Create lightning_logs in cwd"],
    }))
    proc2 = subprocess.run([sys.executable, "check_solution.py"], cwd=prud_sb, capture_output=True, text=True, check=False)
    assert proc2.returncode == 0, proc2.stderr
    assert not (prud_sb / "lightning_logs").exists()
    capture_sandbox(prud_sb, prud_base, prud_frozen, tmp_path / "prud_captured")


def test_engine_stagnation_scheduling_autoretire_and_high_corr_guard(tmp_path: Path):
    task = load_task("prudential_life")
    cfg = build_config(
        task="prudential_life",
        model=_mock_model(),
        num_agents=2,
        num_evaluators=2,
        max_evaluations=30,
        milestone_every=6,
    )
    store = Store(tmp_path / "state.db")
    store.initialize(task="prudential_life", metric_name="QWK", direction="maximize")
    p1 = store.register_baseline(
        {"primary_metric": 0.55, "mean_metric": 0.55, "fold_std": 0.01, "overfit_gap": 0.02},
        0.55,
    )
    store.upsert_branch(name="b-strong", family="lightgbm", strategy="LGBM", priority=2)
    store.upsert_branch(name="b-stalled", family="xgboost", strategy="XGB", priority=2)
    store.upsert_branch(name="b-peer", family="catboost", strategy="CatBoost", priority=2)

    with store.connection(write=True) as conn:
        for jid, br in ((1, "b-strong"), (2, "b-strong"), (3, "b-peer")):
            conn.execute(
                "INSERT INTO jobs(id, parent_id, branch, action, state, finished_order) VALUES (?, ?, ?, 'iterate', 'done', ?)",
                (jid, p1, br, jid),
            )
        conn.execute(
            """INSERT INTO programs(job_id, parent_id, branch, solution_path, oof_path,
               primary_metric, mean_metric, fold_std, objective, accepted)
               VALUES (1, ?, 'b-strong', 'p2.py', 'p2.npy', 0.61, 0.61, 0.01, 0.61, 1)""",
            (p1,),
        )
        p2 = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
        conn.execute(
            """INSERT INTO programs(job_id, parent_id, branch, solution_path, oof_path,
               primary_metric, mean_metric, fold_std, objective, accepted)
               VALUES (3, ?, 'b-peer', 'p3.py', 'p3.npy', 0.60, 0.60, 0.01, 0.60, 1)""",
            (p1,),
        )
        p3 = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
        conn.execute("UPDATE branches SET stagnation=3 WHERE name='b-stalled'")

    # 1) Single stagnant branch triggers stagnation review (not waiting for all branches).
    assert detect_advisor_trigger(store, cfg.search) == "stagnation"

    # 2) Scheduler deprioritizes stagnant branch (even though b-stalled has 0 evals vs b-peer's 1 eval).
    status, _, assign = store.claim_next_round(30, 4, stagnation_limit=cfg.search.stagnation_limit)
    assert status == "reserved" and assign is not None
    assert assign["branch"] == "b-peer"

    # 3) High-correlation synthesize (>= 0.975) is stripped by engine; unaddressed branch at stagnation=4 is auto-retired.
    with store.connection(write=True) as conn:
        conn.execute("UPDATE branches SET stagnation=4 WHERE name='b-stalled'")
    ens = EnsembleResult(
        weights={p2: 0.6, p3: 0.4},
        ensemble_metric=0.62,
        best_single_metric=0.61,
        best_single_id=p2,
        single_metrics={p2: 0.61, p3: 0.60},
        gain=0.01,
        loo_drops={p2: 0.02, p3: 0.01},
        blended_oof=np.zeros(10),
        pairwise_corr=[{"a": p2, "b": p3, "corr": 0.985}],
        extra={"method": "linear_blend"},
    )
    decision = parse_advisor_json(json.dumps({
        "assessment": "Ignore stalled branch and synthesize high-corr pair",
        "global_lessons": [],
        "retire_branches": [],
        "branches": [
            {
                "name": "b-strong",
                "family": "lightgbm",
                "strategy": "LGBM",
                "priority": 3,
                "next_action": "synthesize",
                "next_parent_id": p2,
                "next_partner_id": p3,
                "next_directive": "Copy peer features",
            },
            {"name": "b-stalled", "family": "xgboost", "strategy": "Keep tweaking XGB", "priority": 1},
            {"name": "b-peer", "family": "catboost", "strategy": "CatBoost", "priority": 2},
        ],
    }))
    active_names = apply_advisor_decision(store, cfg, task, decision, trigger="stagnation", advisory_id=1, ens=ens)
    assert "b-stalled" not in active_names
    assert set(active_names) == {"b-strong", "b-peer"}

    b_strong = [b for b in store.branches(active_only=True) if b["name"] == "b-strong"][0]
    assert b_strong["next_action"] is None
    assert b_strong["next_partner_id"] is None

    with store.connection() as conn:
        guard_events = [
            json.loads(r["payload"])
            for r in conn.execute("SELECT payload FROM events WHERE kind='advisor_guardrail'")
        ]
    actions = {ev["action"] for ev in guard_events}
    assert "blocked_high_corr_synthesize" in actions
    assert "auto_retire_stagnant" in actions


def test_single_source_ensemble_config_defaults():
    sc = SearchConfig()
    assert sc.ensemble_max_members == DEFAULT_ENSEMBLE_MAX_MEMBERS == 8
    assert sc.ensemble_max_pool == DEFAULT_ENSEMBLE_MAX_POOL == 16
    assert sc.ensemble_min_weight == DEFAULT_ENSEMBLE_MIN_WEIGHT == 0.05
    assert sc.ensemble_corr_threshold == DEFAULT_ENSEMBLE_CORR_THRESHOLD == 0.990

    pool_sig = inspect.signature(Store.archive_ensemble_pool).parameters
    assert pool_sig["max_pool"].default == DEFAULT_ENSEMBLE_MAX_POOL
    assert pool_sig["corr_threshold"].default == DEFAULT_ENSEMBLE_CORR_THRESHOLD

    for fn in (
        greedy_select_ridge_stacking,
        default_evaluate_ensemble,
        evaluate_task_ensemble,
        taxi_eval_ens,
        taxi_final_test_ens,
        prud_eval_ens,
        prud_final_test_ens,
    ):
        params = inspect.signature(fn).parameters
        assert params["max_members"].default == DEFAULT_ENSEMBLE_MAX_MEMBERS, fn
        assert params["min_weight"].default == DEFAULT_ENSEMBLE_MIN_WEIGHT, fn


def test_taxi_final_test_uses_5fold_bagging(tmp_path: Path):
    root = tmp_path / "taxi_bag"
    prepared = root / "prepared"
    sample = root / "sample"
    private = root / "private"
    prepare_taxi(root / "raw", prepared, sample, private, synthetic=True)

    sol = Path("tasks/pkdd15_taxi/baseline/solution.py").resolve()
    res = taxi_final_test(
        sol, prepared, tmp_path / "ft_single",
        raw_dir=tmp_path, private_dir=private,
        timeout_s=30.0, num_threads=2,
    )
    assert res["bagging_folds"] == 5
    assert "primary_metric" in res
    assert (tmp_path / "ft_single" / "submission.csv").is_file()


def test_parent_dev_reference_handles_timeout_gracefully_and_caches(tmp_path: Path):
    from autoresearch.sampler import _parent_dev_reference

    run_dir = tmp_path / "run"
    (run_dir / "baseline").mkdir(parents=True)
    (run_dir / "baseline" / "solution.py").write_text("x = 1\n", encoding="utf-8")
    (run_dir / "scratch").mkdir(parents=True)
    sample_dir = tmp_path / "sample"
    sample_dir.mkdir()
    slow_check = tmp_path / "slow_check.py"
    slow_check.write_text("import time\ntime.sleep(30)\n", encoding="utf-8")

    store = Store(run_dir / "state.db")
    store.initialize(task="prudential_life", metric_name="QWK", direction="maximize")
    pid = store.register_baseline(
        {"primary_metric": 0.55, "mean_metric": 0.55, "fold_std": 0.01, "overfit_gap": 0.02},
        0.55,
    )

    ref1 = _parent_dev_reference(
        store, pid, sample_dir, slow_check,
        enable_feedback=True, sandbox_threads=1, timeout_s=0.3,
    )
    assert ref1 is None
    cache_file = run_dir / "scratch" / "dev_ref_cache" / f"p{pid}.json"
    assert cache_file.is_file()
    assert json.loads(cache_file.read_text())["skipped_reason"] == "timeout"

    # Second call returns None immediately from cache without spawning slow_check again.
    slow_check.write_text("raise AssertionError('should have hit timeout cache')\n", encoding="utf-8")
    ref2 = _parent_dev_reference(
        store, pid, sample_dir, slow_check,
        enable_feedback=True, sandbox_threads=1, timeout_s=5.0,
    )
    assert ref2 is None


def test_service_tier_propagation_and_models_cfg(tmp_path: Path, monkeypatch):
    from autoresearch.agent_adapter import _write_models_cfg
    from autoresearch.config import build_config

    monkeypatch.setenv("PRO_LLM_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("PRO_LLM_API_KEY", "test-key")

    cfg = build_config(
        task="pkdd15_taxi",
        model="gpt62_sol_high",
        advisor_model="gpt62_sol_high",
        num_agents=1,
        num_evaluators=1,
        effort="medium",
        service_tier="priority",
    )
    assert cfg.research_model.service_tier == "priority"
    assert cfg.advisor_model.service_tier == "priority"

    agent_dir = tmp_path / "agent_with_tier"
    agent_dir.mkdir()
    _write_models_cfg(agent_dir, cfg.research_model.resolve_runtime())
    models_json = json.loads((agent_dir / "models.json").read_text(encoding="utf-8"))
    model_entry = models_json["providers"]["custom"]["models"][0]
    assert model_entry["samplingParams"] == {"service_tier": "priority"}

    cfg_default = build_config(
        task="pkdd15_taxi",
        model="gpt62_sol_high",
        num_agents=1,
        num_evaluators=1,
    )
    assert cfg_default.research_model.service_tier is None
    agent_dir_default = tmp_path / "agent_default"
    agent_dir_default.mkdir()
    _write_models_cfg(agent_dir_default, cfg_default.research_model.resolve_runtime())
    models_json_default = json.loads((agent_dir_default / "models.json").read_text(encoding="utf-8"))
    assert "samplingParams" not in models_json_default["providers"]["custom"]["models"][0]


def test_advisor_respects_memory_and_feedback_ablations(tmp_path: Path):
    from autoresearch.advisor import apply_advisor_decision, build_advisor_prompt
    from autoresearch.config import AblationConfig, build_config
    from autoresearch.task import EnsembleResult, load_task

    task = load_task("pkdd15_taxi")
    run_dir = tmp_path / "adv_ablation"
    (run_dir / "baseline").mkdir(parents=True)
    (run_dir / "baseline" / "solution.py").write_text("x = 1\n", encoding="utf-8")

    store = Store(run_dir / "state.db")
    store.initialize(task="pkdd15_taxi", metric_name="RMSLE", direction="minimize")
    p1 = store.register_baseline(
        {"primary_metric": 0.66, "mean_metric": 0.66, "fold_std": 0.03, "overfit_gap": 0.04},
        0.66,
    )
    store.upsert_branch(name="track-a", family="catboost", strategy="Boosted trees.", priority=3, state="active")
    with store.connection(write=True) as conn:
        conn.execute(
            "INSERT INTO jobs(id, parent_id, branch, action, state) VALUES (1, ?, 'track-a', 'iterate', 'done')",
            (p1,),
        )
        conn.execute(
            "INSERT INTO jobs(id, parent_id, branch, action, state) VALUES (2, ?, 'track-a', 'iterate', 'done')",
            (p1,),
        )
        conn.execute(
            """INSERT INTO branch_ledger(
                   branch, job_id, program_id, parent_id, outcome, reason, axis,
                   primary_metric, delta_vs_parent, ensemble_gain, overfit_gap,
                   hypothesis, rationale, changes_json, duration_s
               ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                "track-a", 1, p1, p1, "win", "new_best", "features",
                0.45, -0.21, 0.012, 0.031,
                "Added velocity features", "Velocity captures trip pace.",
                json.dumps(["Added velocity features"]), 12.0,
            ),
        )
        conn.execute(
            """INSERT INTO branch_ledger(
                   branch, job_id, program_id, parent_id, outcome, reason, axis,
                   primary_metric, delta_vs_parent, ensemble_gain, overfit_gap,
                   hypothesis, rationale, changes_json, duration_s
               ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                "track-a", 2, None, p1, "dead_end", "regressed", "features",
                0.50, 0.05, 0.0, 0.06,
                "Over-parameterized target encoding", "High-cardinality encoding overfits.",
                json.dumps(["Target encoding"]), 10.0,
            ),
        )

    fake_ens = EnsembleResult(
        best_single_id=p1,
        best_single_metric=0.66,
        ensemble_metric=0.64,
        gain=0.02,
        weights={p1: 1.0},
        single_metrics={p1: 0.66},
        loo_drops={p1: 0.02},
        pairwise_corr=[{"a": p1, "b": p1, "corr": 0.99}],
        blended_oof=None,
        extra={"method": "ridge_stacking"},
    )

    cfg_full = build_config(task="pkdd15_taxi", model="gpt62_sol_high", num_agents=1, num_evaluators=1)
    p_full = build_advisor_prompt(store, cfg_full, task, None, "milestone", ens=fake_ens)
    assert "Validated Wins:" in p_full
    assert "Dead Ends:" in p_full
    assert "Added velocity features" in p_full
    assert "Over-parameterized target encoding" in p_full
    assert "Current Archive Ensemble / Stacking Status" in p_full
    assert "fold_std=" in p_full
    assert "overfit_gap=" in p_full
    assert "ens_w=" in p_full

    cfg_no_mem = build_config(
        task="pkdd15_taxi", model="gpt62_sol_high", num_agents=1, num_evaluators=1,
        ablation=AblationConfig(enable_memory=False, enable_feedback=True, enable_planning=True),
    )
    p_no_mem = build_advisor_prompt(store, cfg_no_mem, task, None, "milestone", ens=fake_ens)
    assert "Validated Wins:" not in p_no_mem
    assert "Dead Ends:" not in p_no_mem
    assert "Added velocity features" not in p_no_mem
    assert "Over-parameterized target encoding" not in p_no_mem
    assert "Current Archive Ensemble / Stacking Status" in p_no_mem
    apply_advisor_decision(
        store, cfg_no_mem, task,
        {
            "assessment": "ok",
            "global_lessons": ["Should not be persisted when enable_memory=False"],
            "retire_branches": [],
            "branches": [{
                "name": "track-a", "family": "catboost", "priority": 3,
                "strategy": "Keep iterating.", "next_action": None,
                "next_parent_id": None, "next_partner_id": None, "next_directive": None,
            }],
        },
        trigger="milestone", advisory_id=1, ens=fake_ens,
    )
    assert store.global_lessons() == []

    cfg_no_fb = build_config(
        task="pkdd15_taxi", model="gpt62_sol_high", num_agents=1, num_evaluators=1,
        ablation=AblationConfig(enable_memory=True, enable_feedback=False, enable_planning=True),
    )
    p_no_fb = build_advisor_prompt(store, cfg_no_fb, task, None, "milestone", ens=fake_ens)
    assert "Validated Wins:" in p_no_fb
    assert "Dead Ends:" in p_no_fb
    assert "Current Archive Ensemble / Stacking Status" not in p_no_fb
    assert "Pairwise OOF error correlations" not in p_no_fb
    assert "fold_std=" not in p_no_fb
    assert "overfit_gap=" not in p_no_fb
    assert "ens_w=" not in p_no_fb
    assert "ens_gain=" not in p_no_fb
    assert "gap=0.0310" not in p_no_fb
