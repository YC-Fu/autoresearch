from concurrent.futures import ThreadPoolExecutor
import json
import subprocess
import sys
from threading import Barrier

import numpy as np
import pytest

from autoresearch.agent_adapter import MockAgentAdapter
from autoresearch.config import SearchConfig, load_model_spec
from autoresearch.db import Store
from autoresearch.evaluator import evaluate_ensemble_gain, record_result
from autoresearch.metrics import Direction
from autoresearch.sandbox import capture_sandbox, create_sandbox
from autoresearch.task import load_task


def test_wal_atomic_claims_work_orders_and_crash_recovery(tmp_path):
    store = Store(tmp_path / "state.db")
    store.initialize(task="pkdd15_taxi", metric_name="RMSLE", direction="minimize")
    store.register_baseline({"primary_metric": 0.60, "mean_metric": 0.60, "fold_std": 0.0}, 0.60)

    # Empty queue requests a plan.
    assert store.claim_work_order_and_reserve(30, 2) == ("need_plan", None, None)

    store.enqueue_work_orders(None, [
        {"action": "branch", "branch": "lgbm-core", "parent_id": 1, "goal": "branch lgbm"},
        {"action": "branch", "branch": "xgb-core", "parent_id": 1, "goal": "branch xgb"},
        {"action": "branch", "branch": "ordinal", "parent_id": 1, "goal": "branch ordinal"},
    ])
    state1, job1, order1 = store.claim_work_order_and_reserve(30, 2)
    state2, job2, order2 = store.claim_work_order_and_reserve(30, 2)
    assert (state1, order1["branch"]) == ("reserved", "lgbm-core")
    assert (state2, order2["branch"]) == ("reserved", "xgb-core")
    # Pending limit=2 blocks 3rd claim.
    assert store.claim_work_order_and_reserve(30, 2) == ("full", None, None)

    # Recover releases claimed work orders for abandoned preparing jobs!
    store.recover()
    assert len(store.queued_work_orders()) == 3
    with store.connection() as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 0

    # Concurrent claim test on 24 pending jobs.
    with store.connection(write=True) as conn:
        conn.executemany("INSERT INTO jobs(state) VALUES ('pending')", [()] * 24)
    ready = Barrier(8)

    def claim_jobs():
        ready.wait()
        ids = []
        while row := store.claim():
            ids.append(row["id"])
        return ids

    with ThreadPoolExecutor(max_workers=8) as pool:
        claims = [job_id for batch in pool.map(lambda _: claim_jobs(), range(8)) for job_id in batch]
    assert len(claims) == len(set(claims)) == 24
    store.recover()
    with store.connection() as conn:
        assert conn.execute("SELECT COUNT(*) FROM jobs WHERE state='pending'").fetchone()[0] == 24


def test_dynamic_tree_archiving_floor_and_ensemble_pool(tmp_path):
    store = Store(tmp_path / "state.db")
    store.initialize(task="pkdd15_taxi", metric_name="RMSLE", direction="minimize")
    store.register_baseline({"primary_metric": 0.60, "mean_metric": 0.60, "fold_std": 0.0}, 0.60)
    search = SearchConfig(stage1_margin=0.20, ensemble_min_gain=0.0005)

    def run_job(branch, parent_id, score, *, action="iterate", ens_gain=None, oof_vec=None):
        store.enqueue_work_orders(None, [
            {"action": action, "branch": branch, "parent_id": parent_id, "goal": f"goal {score}"},
        ])
        state, job_id, _ = store.claim_work_order_and_reserve(50, 50)
        assert state == "reserved"
        route = {"branch": branch, "parent_id": parent_id, "partner_id": None, "tier": "main", "action": action}
        hyp = {"hypothesis": f"h{score}", "rationale": "r", "axis": "model", "expected_slice_impact": "all"}
        meta = {"input_tokens": 1, "output_tokens": 1, "cost_usd": 0.0, "simulated": True}
        store.enqueue(job_id, route, f"s{job_id}.py", hyp, meta, None)
        job = store.claim()
        if oof_vec is not None:
            eval_dir = tmp_path / "evaluations" / str(job_id)
            eval_dir.mkdir(parents=True, exist_ok=True)
            np.save(eval_dir / "oof_preds.npy", oof_vec, allow_pickle=False)
        result = {"status": "evaluated", "primary_metric": score, "mean_metric": score, "fold_std": 0.0}
        return job_id, record_result(store, job, result, search, Direction.MINIMIZE, ensemble_gain=ens_gain)

    # New global bests recorded cleanly as new_best.
    _, r1 = run_job("lgbm-core", 1, 0.52, action="branch", oof_vec=np.array([10.0, 20.0, 30.0, 40.0]))
    _, r2 = run_job("lgbm-core", r1["program_id"], 0.45, oof_vec=np.array([10.5, 20.5, 29.5, 40.5]))
    assert r1["disposition"] == "new_best" and r2["disposition"] == "new_best"

    # Orthogonal candidate worse standalone (0.47 > 0.45) with ensemble_gain is archived as ensemble_gain.
    _, r3 = run_job("xgb-core", 1, 0.47, action="branch", ens_gain=0.002, oof_vec=np.array([40.0, 30.0, 20.0, 10.0]))
    assert r3["accepted"] is True and r3["disposition"] == "ensemble_gain"

    # Non-best candidate still within baseline floor (0.55 < 0.60 + 0.20) is archived cleanly for tree memory & branching.
    _, r4 = run_job("ordinal", 1, 0.55, action="branch", oof_vec=np.array([15.0, 25.0, 15.0, 25.0]))
    assert r4["accepted"] is True and r4["disposition"] == "archived"

    # Catastrophic candidate outside baseline + stage1_margin (0.95 > 0.80) is rejected as below_floor.
    _, r5 = run_job("bad-branch", 1, 0.95, action="branch", oof_vec=np.array([1.0, 1.0, 1.0, 1.0]))
    assert r5["accepted"] is False and r5["disposition"] == "below_floor"

    # Archive ensemble pool includes best per distinct valid branch (0.45, 0.47, 0.55), excludes below_floor (0.95)
    # and skips near-identical clone (0.52 correlates > 0.999 with 0.45).
    pool = store.archive_ensemble_pool(max_pool=8, corr_threshold=0.990)
    pool_metrics = [round(p["primary_metric"], 2) for p in pool]
    assert pool_metrics == [0.45, 0.47, 0.55]

    # Strong-baseline MAXIMIZE check (e.g. Prudential baseline 0.655, stage1_margin 0.08):
    store2 = Store(tmp_path / "state2.db")
    store2.initialize(task="prudential_life", metric_name="QWK", direction="maximize")
    store2.register_baseline({"primary_metric": 0.655, "mean_metric": 0.655, "fold_std": 0.005}, 0.654)
    search2 = SearchConfig(stage1_margin=0.08, ensemble_min_gain=0.0003)

    def run_max_job(branch, parent_id, score, *, action="branch"):
        store2.enqueue_work_orders(None, [
            {"action": action, "branch": branch, "parent_id": parent_id, "goal": f"goal {score}"},
        ])
        state, jid, _ = store2.claim_work_order_and_reserve(50, 50)
        assert state == "reserved"
        route = {"branch": branch, "parent_id": parent_id, "partner_id": None, "tier": "main", "action": action}
        hyp = {"hypothesis": f"h{score}", "rationale": "r", "axis": "model", "expected_slice_impact": "all"}
        meta = {"input_tokens": 1, "output_tokens": 1, "cost_usd": 0.0, "simulated": True}
        store2.enqueue(jid, route, f"s{jid}.py", hyp, meta, None)
        job = store2.claim()
        res = {"status": "evaluated", "primary_metric": score, "mean_metric": score, "fold_std": 0.005}
        return jid, record_result(store2, job, res, search2, Direction.MAXIMIZE)

    _, r_seed = run_max_job("xgb-core", 1, 0.635, action="branch")
    assert r_seed["accepted"] is True and r_seed["disposition"] == "archived"
    _, r_iter = run_max_job("xgb-core", r_seed["program_id"], 0.662, action="iterate")
    assert r_iter["accepted"] is True and r_iter["disposition"] == "new_best"
    _, r_cat = run_max_job("weak-linear", 1, 0.50, action="branch")
    assert r_cat["accepted"] is False and r_cat["disposition"] == "below_floor"


def test_evaluate_ensemble_gain_with_real_taxi_task(tmp_path, prepared):
    from tasks.pkdd15_taxi.evaluate import ValidationData, rmsle

    task = load_task("pkdd15_taxi")
    data = ValidationData(prepared[0])
    try:
        targets = data.targets()
        log_t = np.log1p(targets)
        rng = np.random.default_rng(7)
        err_base = rng.normal(0.0, 0.60, size=len(targets))
        err_a = rng.normal(0.0, 0.30, size=len(targets))
        err_b = rng.normal(0.0, 0.31, size=len(targets))  # Slightly worse standalone, independent error!
        oof_base = np.expm1(np.clip(log_t + err_base, 0.0, 12.0))
        oof_a = np.expm1(np.clip(log_t + err_a, 0.0, 12.0))
        oof_b = np.expm1(np.clip(log_t + err_b, 0.0, 12.0))
        m_base, m_a, m_b = rmsle(targets, oof_base), rmsle(targets, oof_a), rmsle(targets, oof_b)

        store = Store(tmp_path / "state.db")
        store.initialize(**task.metadata())
        (tmp_path / "baseline").mkdir()
        np.save(tmp_path / "baseline/oof_preds.npy", oof_base, allow_pickle=False)
        store.register_baseline({"primary_metric": m_base, "mean_metric": m_base, "fold_std": 0.0}, m_base)

        (tmp_path / "evaluations/1").mkdir(parents=True)
        np.save(tmp_path / "evaluations/1/oof_preds.npy", oof_a, allow_pickle=False)
        with store.connection(write=True) as conn:
            conn.execute("INSERT INTO jobs(state, branch, action, parent_id, status, accepted) VALUES ('done', 'lgbm-core', 'branch', 1, 'evaluated', 1)")
            conn.execute(
                """INSERT INTO programs(job_id, parent_id, branch, solution_path, oof_path,
                   primary_metric, mean_metric, fold_std, objective, accepted)
                   VALUES (1, 1, 'lgbm-core', 's1.py', 'evaluations/1/oof_preds.npy', ?, ?, 0.0, ?, 1)""",
                (m_a, m_a, m_a),
            )
            conn.execute("INSERT INTO jobs(state, branch, action, parent_id) VALUES ('running', 'xgb-core', 'branch', 1)")
            job_b = conn.execute("SELECT * FROM jobs WHERE id=2").fetchone()
        (tmp_path / "evaluations/2").mkdir(parents=True)
        np.save(tmp_path / "evaluations/2/oof_preds.npy", oof_b, allow_pickle=False)

        search = SearchConfig(ensemble_min_gain=0.0003)
        gain = evaluate_ensemble_gain(
            store, job_b, {"status": "evaluated", "primary_metric": m_b, "mean_metric": m_b, "fold_std": 0.0},
            search, task, data,
        )
        assert gain is not None and gain > 0.01
    finally:
        data.close()


def test_sandbox_allowlist_and_mock_artifacts(tmp_path, prepared):
    task = load_task("pkdd15_taxi")
    parent = task.baseline_solution_path
    sandbox = tmp_path / "sandbox"
    model = load_model_spec("qwen4_35b_a3b")
    frozen = create_sandbox(sandbox, parent, "Parent program 1.\n", prepared[1],
                            task.program_md_path, check_script_path=task.check_script_path)
    assert {item.name for item in sandbox.iterdir()} == {
        "AGENTS.md", "program.md", "check_solution.py", "round_brief.md", "data_sample", "workspace"
    }
    check_code = subprocess.run([sys.executable, "check_solution.py", "--code-only"],
                                cwd=sandbox, capture_output=True, text=True)
    assert check_code.returncode == 0, check_code.stderr
    assert "OK contract:" in check_code.stdout
    assert "OK dev_eval: RMSLE=" in check_code.stdout
    check_missing_hyp = subprocess.run([sys.executable, "check_solution.py"],
                                       cwd=sandbox, capture_output=True, text=True)
    assert check_missing_hyp.returncode != 0
    assert not (sandbox / "workspace" / "__pycache__").exists()
    assert not (sandbox / "data_sample" / "__pycache__").exists()

    metadata = MockAgentAdapter(task.mock_proposal).propose(sandbox, model, round_id=1)
    check_full = subprocess.run([sys.executable, "check_solution.py"],
                                cwd=sandbox, capture_output=True, text=True)
    assert check_full.returncode == 0, check_full.stderr
    assert "OK hypothesis:" in check_full.stdout

    output = tmp_path / "artifact"
    hypothesis = capture_sandbox(sandbox, parent, frozen, output)
    assert metadata.simulated and metadata.cost_usd > 0
    assert hypothesis["axis"] == "prediction_scale"
    assert "+PREDICTION_SCALE" in (output / "proposal.diff").read_text()
    cache = sandbox / "workspace" / "__pycache__"
    cache.mkdir()
    bytecode = cache / "solution.cpython-313.pyc"
    bytecode.write_bytes(b"")
    capture_sandbox(sandbox, parent, frozen, output)
    assert not (output / "__pycache__").exists()
    bytecode.unlink()
    cache.rmdir()
    forbidden = sandbox / "data_sample" / "forbidden.txt"
    forbidden.write_text("not allowed")
    with pytest.raises(ValueError, match="allowlist"):
        capture_sandbox(sandbox, parent, frozen, output)
    forbidden.unlink()
    brief = sandbox / "round_brief.md"
    brief.chmod(0o600)
    brief.write_text("changed")
    with pytest.raises(ValueError, match="read-only input"):
        capture_sandbox(sandbox, parent, frozen, output)
