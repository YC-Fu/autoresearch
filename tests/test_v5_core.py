"""Core v5 tests: config, hardware env, Step 0 EDA, Milestone Advisor, and ablation isolation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from autoresearch.advisor import (
    apply_advisor_decision,
    build_round_brief,
    detect_advisor_trigger,
    parse_advisor_json,
    resolve_branch_ensemble_reference,
)
from autoresearch.config import AblationConfig, ModelSpec, build_config, build_worker_env, default_evaluator_threads
from autoresearch.db import Store
from autoresearch.eda import strip_baseline_slices_section
from autoresearch.task import EnsembleResult, load_task


def _mock_model() -> ModelSpec:
    return ModelSpec(
        provider="mock",
        base_url_env="MOCK_BASE_URL",
        api_key_env="MOCK_API_KEY",
        model_id="mock-model",
        reasoning_effort="medium",
        timeout_s=60,
    )


def test_default_evaluator_threads_and_worker_env():
    threads = default_evaluator_threads(2)
    assert 2 <= threads <= 6
    env = build_worker_env(4, gpu_mem_fraction=0.45, isolated=True)
    assert env["OMP_NUM_THREADS"] == "4"
    assert env["AUTORESEARCH_NUM_THREADS"] == "4"
    assert env["AUTORESEARCH_GPU_MEM_FRACTION"] == "0.45"
    assert "PYTORCH_CUDA_ALLOC_CONF" in env
    if Path("/usr/lib/wsl/lib").is_dir():
        assert "/usr/lib/wsl/lib" in env.get("LD_LIBRARY_PATH", "")


def test_build_config_and_ablation_flags():
    cfg = build_config(
        task="prudential_life",
        model=_mock_model(),
        num_agents=2,
        num_evaluators=2,
        max_evaluations=15,
        milestone_every=5,
        ablation=AblationConfig(enable_memory=False, enable_feedback=False, enable_planning=False),
    )
    assert cfg.task == "prudential_life"
    assert cfg.models.main.model_id == "mock-model"
    assert cfg.search.milestone_every == 5
    assert cfg.execution.timeout_s == 600
    assert cfg.search.soft_runtime_s == 300
    assert cfg.ablation.enable_planning is False
    assert cfg.ablation.enable_memory is False
    assert cfg.ablation.enable_feedback is False


def test_strip_baseline_slices_section():
    md = (
        "# Step 0 EDA\n\n"
        "## Dataset Overview\n- rows=100\n\n"
        "## Baseline High-Weight Error Slice Profile (P1)\n- slice A: 0.5\n\n"
        "## Domain EDA\n- detail\n"
    )
    stripped = strip_baseline_slices_section(md)
    assert "Dataset Overview" in stripped
    assert "Domain EDA" in stripped
    assert "Baseline High-Weight Error Slice Profile" not in stripped


def test_advisor_trigger_cadence_and_family_dedup(tmp_path: Path):
    task = load_task("prudential_life")
    cfg = build_config(
        task="prudential_life",
        model=_mock_model(),
        num_agents=2,
        num_evaluators=2,
        max_evaluations=20,
        milestone_every=5,
    )
    store = Store(tmp_path / "state.db")
    store.initialize(task="prudential_life", metric_name="QWK", direction="maximize")
    store.register_baseline(
        {"primary_metric": 0.55, "mean_metric": 0.55, "fold_std": 0.01, "overfit_gap": 0.02},
        0.55,
    )

    assert detect_advisor_trigger(store, cfg.search) == "opening"

    raw = json.dumps({
        "summary": "Opening tracks",
        "global_lessons": ["Lesson 1"],
        "branches": [
            {"name": "lgbm-reg", "family": "lightgbm", "strategy": "LGBM", "priority": 2},
            {"name": "lgbm-dup", "family": "lightgbm", "strategy": "Dup", "priority": 1},
            {"name": "cat-ord", "family": "catboost", "strategy": "Cat", "priority": 2},
            {"name": "mlp-tab", "family": "pytorch_mlp", "strategy": "MLP", "priority": 1},
        ],
        "retire_branches": [],
    })
    parsed = parse_advisor_json(raw)
    apply_advisor_decision(store, cfg, task, parsed, trigger="opening", advisory_id=None)
    active = store.branches(active_only=True)
    assert len(active) == 3
    assert {str(b["name"]) for b in active} == {"lgbm-reg", "cat-ord", "mlp-tab"}
    assert store.global_lessons() == ["Lesson 1"]

    # Between milestones: 0 advisor triggers
    assert detect_advisor_trigger(store, cfg.search) is None

    # All branches stagnant >= 3 after >= 3 completed evals -> stagnation trigger
    with store.connection(write=True) as conn:
        for jid in (1, 2, 3):
            conn.execute(
                "INSERT INTO jobs(id, parent_id, branch, action, state, finished_order) VALUES (?, 1, 'lgbm-reg', 'iterate', 'done', ?)",
                (jid, jid),
            )
        conn.execute("UPDATE branches SET stagnation=3 WHERE state='active'")
    assert detect_advisor_trigger(store, cfg.search) == "stagnation"


def test_round_brief_ablation_isolation_and_ensemble_reference(tmp_path: Path):
    task = load_task("prudential_life")
    store = Store(tmp_path / "state.db")
    store.initialize(task="prudential_life", metric_name="QWK", direction="maximize")
    p1 = store.register_baseline(
        {"primary_metric": 0.55, "mean_metric": 0.55, "fold_std": 0.01, "overfit_gap": 0.02},
        0.55,
    )
    (tmp_path / "baseline").mkdir()
    (tmp_path / "baseline" / "solution.py").write_text("# p1\n")
    (tmp_path / "baseline" / "diagnostics.json").write_text(json.dumps({
        "primary_metric": 0.55, "overfit_gap": 0.02, "fold_std": 0.01,
        "slices": {"BMI": {"<0.38": {"count": 100, "qwk": 0.50}}},
    }))

    store.upsert_branch(name="lgbm-reg", family="lightgbm", strategy="LGBM reg", priority=2)
    with store.connection(write=True) as conn:
        conn.execute(
            """INSERT INTO jobs(id, parent_id, branch, action, state) VALUES (1, ?, 'lgbm-reg', 'iterate', 'done')""",
            (p1,),
        )
        conn.execute(
            """INSERT INTO jobs(id, parent_id, branch, action, state) VALUES (2, ?, 'lgbm-reg', 'iterate', 'done')""",
            (p1,),
        )
        conn.execute(
            """INSERT INTO programs(job_id, parent_id, branch, solution_path, oof_path, diagnostics_path,
               primary_metric, mean_metric, fold_std, overfit_gap, objective, accepted)
               VALUES (1, ?, 'lgbm-reg', 'programs/p2/solution.py', 'programs/p2/oof_preds.npy',
                       'programs/p2/diagnostics.json', 0.58, 0.58, 0.01, 0.05, 0.58, 1)""",
            (p1,),
        )
        p2 = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
        conn.execute(
            """INSERT INTO branch_ledger(branch, job_id, program_id, parent_id, outcome, reason,
               axis, changes_json, hypothesis, rationale, primary_metric, delta_vs_parent)
               VALUES ('lgbm-reg', 1, ?, ?, 'win', 'new_best', 'features',
                       '["Added BMI*Age"]', 'BMI*Age', 'Interaction', 0.58, 0.03)""",
            (p2, p1),
        )
    (tmp_path / "programs" / "p2").mkdir(parents=True)
    (tmp_path / "programs" / "p2" / "solution.py").write_text("# p2\n")
    (tmp_path / "programs" / "p2" / "diagnostics.json").write_text(json.dumps({
        "primary_metric": 0.58, "overfit_gap": 0.05, "fold_std": 0.01,
        "slices": {"BMI": {"<0.38": {"count": 100, "qwk": 0.52}}},
    }))
    store.replace_global_lessons(None, ["Missing count is predictive."])

    # Ensemble reference resolves when branch's highest-weight node differs from parent_id
    with store.connection(write=True) as conn:
        conn.execute(
            """INSERT INTO programs(job_id, parent_id, branch, solution_path, oof_path, diagnostics_path,
               primary_metric, mean_metric, fold_std, overfit_gap, objective, accepted)
               VALUES (2, ?, 'lgbm-reg', 'programs/p3/solution.py', 'programs/p3/oof_preds.npy',
                       'programs/p3/diagnostics.json', 0.57, 0.57, 0.01, 0.02, 0.57, 1)""",
            (p1,),
        )
        p3 = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
    ens = EnsembleResult(
        weights={p3: 0.6, p2: 0.4},
        ensemble_metric=0.60,
        best_single_metric=0.58,
        best_single_id=p2,
        single_metrics={p2: 0.58, p3: 0.57},
        gain=0.02,
        loo_drops={p3: 0.02, p2: 0.03},
        blended_oof=np.zeros(10),
        pairwise_corr={},
        extra={},
    )
    ref = resolve_branch_ensemble_reference(store, "lgbm-reg", p2, ens)
    assert ref is not None and ref["program_id"] == p3

    assignment = {
        "branch": "lgbm-reg", "family": "lightgbm", "strategy": "LGBM reg",
        "action": "iterate", "parent_id": p2, "partner_id": None, "directive": "Focus on BMI",
    }

    # Full mode
    cfg_full = build_config(task="prudential_life", model=_mock_model(), num_agents=2, num_evaluators=2)
    _, full_brief, _, _ = build_round_brief(store, 1, assignment, cfg_full, task, None, has_check_script=True)
    assert "Validated Wins" in full_brief
    assert "Missing count is predictive." in full_brief
    assert "overfit_gap" in full_brief
    assert "Focus on BMI" in full_brief

    # --no-memory
    cfg_nm = build_config(
        task="prudential_life", model=_mock_model(), num_agents=2, num_evaluators=2,
        ablation=AblationConfig(enable_memory=False),
    )
    _, nm_brief, _, _ = build_round_brief(store, 1, assignment, cfg_nm, task, None, has_check_script=True)
    assert "Validated Wins" not in nm_brief
    assert "Missing count is predictive." not in nm_brief

    # --no-feedback
    cfg_nf = build_config(
        task="prudential_life", model=_mock_model(), num_agents=2, num_evaluators=2,
        ablation=AblationConfig(enable_feedback=False),
    )
    _, nf_brief, _, _ = build_round_brief(store, 1, assignment, cfg_nf, task, None, has_check_script=True)
    assert "overfit_gap" not in nf_brief
    assert "fold_std" not in nf_brief
    assert "<0.38" not in nf_brief
    assert "Error Slices" not in nf_brief


def test_final_test_resolves_null_evaluator_threads():
    from scripts.final_test import _resolve_final_test_threads

    assert _resolve_final_test_threads({"evaluator_threads": None}) == default_evaluator_threads(1)
    assert _resolve_final_test_threads({}) == default_evaluator_threads(1)
    assert _resolve_final_test_threads({"evaluator_threads": 3}) == 3


def test_prudential_ridge_stacking_does_not_force_weak_candidates():
    import importlib

    ev = importlib.import_module("tasks.prudential_life.evaluate")
    rng = np.random.default_rng(7)
    n = 600
    fold_ids = np.arange(n, dtype=np.int64) % 5
    latent = rng.normal(0.0, 1.0, size=n)
    bins = np.quantile(latent, np.linspace(0.0, 1.0, 9)[1:-1])
    y_true = (np.digitize(latent, bins) + 1).astype(np.int64)

    # Two complementary strong models with 2D cumulative probabilities + two noisy weak models
    s1 = latent + rng.normal(0.0, 0.35, size=n)
    s2 = latent + rng.normal(0.0, 0.40, size=n)
    p1 = 1.0 / (1.0 + np.exp(-(s1[:, None] - bins[None, :]) * 2.5))
    p2 = 1.0 / (1.0 + np.exp(-(s2[:, None] - bins[None, :]) * 2.5))
    weak1 = rng.normal(4.5, 1.8, size=n)
    weak2 = rng.normal(4.5, 1.8, size=n)
    weak_p = rng.uniform(0.0, 1.0, size=(n, 7))

    clean_cands = [
        {"program_id": 10, "oof": 1.0 + p1.sum(axis=1), "oof_proba": p1},
        {"program_id": 20, "oof": 1.0 + p2.sum(axis=1), "oof_proba": p2},
    ]
    polluted_cands = [
        *clean_cands,
        {"program_id": 1, "oof": weak1, "oof_proba": weak_p},
        {"program_id": 2, "oof": weak2, "oof_proba": weak_p},
    ]

    clean_res = ev._evaluate_qwk_ensemble(y_true, fold_ids, 5, clean_cands)
    polluted_res = ev._evaluate_qwk_ensemble(y_true, fold_ids, 5, polluted_cands)
    assert polluted_res.ensemble_metric >= clean_res.ensemble_metric - 1e-4
    if polluted_res.extra.get("method") == "ridge_stacking":
        assert 1 not in polluted_res.extra["stack_member_ids"]
        assert 2 not in polluted_res.extra["stack_member_ids"]


def test_taxi_ridge_stacking_does_not_force_weak_candidates():
    import importlib

    ev = importlib.import_module("tasks.pkdd15_taxi.evaluate")
    rng = np.random.default_rng(11)
    n = 500
    fold_sizes = [100] * 5
    log_y = rng.normal(6.2, 0.6, size=n)
    y_true = np.expm1(log_y)

    # Biased-scale complementary strong models so Ridge stacking helps over convex blend
    m1 = np.expm1(0.85 * log_y + 0.9 + rng.normal(0.0, 0.15, size=n))
    m2 = np.expm1(1.10 * log_y - 0.6 + rng.normal(0.0, 0.15, size=n))
    weak1 = np.expm1(rng.normal(6.2, 1.2, size=n))
    weak2 = np.expm1(rng.normal(6.2, 1.2, size=n))

    clean_cands = [{"program_id": 10, "oof": m1}, {"program_id": 20, "oof": m2}]
    polluted_cands = [
        *clean_cands,
        {"program_id": 1, "oof": weak1},
        {"program_id": 2, "oof": weak2},
    ]

    clean_res = ev._evaluate_log_convex_ensemble(y_true, fold_sizes, clean_cands)
    polluted_res = ev._evaluate_log_convex_ensemble(y_true, fold_sizes, polluted_cands)
    assert polluted_res.ensemble_metric <= clean_res.ensemble_metric + 1e-4
    if polluted_res.extra.get("method") == "ridge_stacking":
        assert 1 not in polluted_res.extra["stack_member_ids"]
        assert 2 not in polluted_res.extra["stack_member_ids"]
