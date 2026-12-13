from concurrent.futures import ThreadPoolExecutor
import json
import subprocess
import sys
from threading import Barrier

import numpy as np
import pytest

from autoresearch.agent_adapter import MockAgentAdapter
from autoresearch.config import SearchConfig, load_model_spec
from autoresearch.db import Store, population
from autoresearch.evaluator import evaluate_ensemble_admission, record_result
from autoresearch.metrics import Direction
from autoresearch.sandbox import capture_sandbox, create_sandbox
from autoresearch.task import load_task


def test_wal_atomic_claims_work_orders_and_crash_recovery(tmp_path):
    store = Store(tmp_path / "state.db")
    store.initialize(task="pkdd15_taxi", metric_name="RMSLE", direction="minimize")
    store.register_baseline({"primary_metric": 0.60, "mean_metric": 0.60, "fold_std": 0.0}, 0.60, 3)

    # Empty queue requests a plan.
    assert store.claim_work_order_and_reserve(30, 2) == ("need_plan", None, None)

    store.enqueue_work_orders(None, [
        {"action": "seed", "track_id": 0, "parent_id": 1, "goal": "seed 0"},
        {"action": "seed", "track_id": 1, "parent_id": 1, "goal": "seed 1"},
        {"action": "seed", "track_id": 2, "parent_id": 1, "goal": "seed 2"},
    ])
    state1, job1, order1 = store.claim_work_order_and_reserve(30, 2)
    state2, job2, order2 = store.claim_work_order_and_reserve(30, 2)
    assert (state1, order1["track_id"]) == ("reserved", 0)
    assert (state2, order2["track_id"]) == ("reserved", 1)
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


def test_pivot_grace_window_3path_acceptance_and_archive_pool(tmp_path):
    store = Store(tmp_path / "state.db")
    store.initialize(task="pkdd15_taxi", metric_name="RMSLE", direction="minimize")
    store.register_baseline({"primary_metric": 0.60, "mean_metric": 0.60, "fold_std": 0.0}, 0.60, 2)
    search = SearchConfig(islands=2, island_top_k=2, ensemble_min_gain=0.0005)

    def run_job(track_id, parent_id, score, *, action="deepen", ens_gain=None, oof_vec=None):
        store.enqueue_work_orders(None, [
            {"action": action, "track_id": track_id, "parent_id": parent_id, "goal": f"goal {score}"},
        ])
        state, job_id, _ = store.claim_work_order_and_reserve(50, 50)
        assert state == "reserved"
        with store.connection() as conn:
            gen = conn.execute("SELECT generation FROM islands WHERE id=?", (track_id,)).fetchone()[0]
        route = {"island": track_id, "generation": gen, "parent_id": parent_id,
                 "partner_id": None, "tier": "main", "reason": action}
        hyp = {"hypothesis": f"h{score}", "rationale": "r", "axis": "model", "expected_slice_impact": "all"}
        meta = {"input_tokens": 1, "output_tokens": 1, "cost_usd": 0.0, "simulated": True}
        store.enqueue(job_id, route, f"s{job_id}.py", hyp, meta, None)
        job = store.claim()
        if oof_vec is not None:
            eval_dir = tmp_path / "evaluations" / str(job_id)
            eval_dir.mkdir(parents=True, exist_ok=True)
            np.save(eval_dir / "oof_preds.npy", oof_vec, allow_pickle=False)
        result = {"status": "evaluated", "primary_metric": score, "mean_metric": score, "fold_std": 0.0}
        return job_id, record_result(store, job, result, search, Direction.MINIMIZE, ensemble_admission_gain=ens_gain)

    # Path 2: standalone track objective improvement + Top-K trim.
    j1, r1 = run_job(0, 1, 0.52, oof_vec=np.array([10.0, 20.0, 30.0, 40.0]))
    j2, r2 = run_job(0, 2, 0.48, oof_vec=np.array([11.0, 19.0, 31.0, 39.0]))
    j3, r3 = run_job(0, 3, 0.45, oof_vec=np.array([10.5, 20.5, 29.5, 40.5]))
    assert r1["disposition"] == "keep" and r2["disposition"] == "keep" and r3["disposition"] == "keep"

    # Regression rejected when no ensemble gain.
    j4, r4 = run_job(0, 4, 0.50)
    assert r4["accepted"] is False and r4["disposition"] == "revert"

    # Path 3: orthogonal candidate worse standalone (0.47 > 0.45) admitted via ensemble_admission_gain!
    j5, r5 = run_job(0, 4, 0.47, ens_gain=0.002, oof_vec=np.array([40.0, 30.0, 20.0, 10.0]))
    assert r5["accepted"] is True and r5["disposition"] == "keep_ensemble"

    # Pivot track 0 cleanly to baseline with 2-round grace window.
    new_gen, seed_id = store.pivot_track(0, "Neural MLP paradigm", grace_rounds=2)
    assert new_gen == 1 and seed_id == 1

    # Path 1: grace-window round 1 beats baseline (0.55 < 0.60) -> keep_grace, even though worse than gen0 0.45!
    j6, r6 = run_job(0, 1, 0.55, action="pivot", oof_vec=np.array([15.0, 25.0, 15.0, 25.0]))
    assert r6["accepted"] is True and r6["disposition"] == "keep_grace"
    with store.connection() as conn:
        tr0 = conn.execute("SELECT * FROM islands WHERE id=0").fetchone()
        assert tr0["grace_remaining"] == 1 and tr0["stagnation"] == 0

    # Grace-window round 2 beats round-1 seed (0.51 < 0.55) -> keep_grace, grace decrements to 0.
    with store.connection() as conn:
        p6_id = conn.execute("SELECT id FROM programs WHERE job_id=?", (j6,)).fetchone()[0]
    j7, r7 = run_job(0, p6_id, 0.51, action="deepen", oof_vec=np.array([14.0, 26.0, 16.0, 24.0]))
    assert r7["accepted"] is True and r7["disposition"] == "keep_grace"
    with store.connection() as conn:
        tr0 = conn.execute("SELECT * FROM islands WHERE id=0").fetchone()
        assert tr0["grace_remaining"] == 0

    # Archive ensemble pool preserves BOTH gen0 champion (0.45), gen1 champion (0.51), and diverse runner-up (0.47)!
    pool = store.archive_ensemble_pool(max_pool=8, corr_threshold=0.990)
    pool_metrics = [round(p["primary_metric"], 2) for p in pool]
    assert 0.45 in pool_metrics and 0.51 in pool_metrics and 0.47 in pool_metrics

    # Strong-baseline grace test (MAXIMIZE, e.g. Prudential baseline 0.655):
    # A clean new paradigm seed (0.635) below baseline but within stage1_margin (0.08) is kept via keep_grace,
    # then a follow-up deepen (0.648 > 0.635) improves the track's own champion (not shadowed by P1) -> keep!
    # A catastrophic seed (0.50 < 0.655 - 0.08) is still rejected!
    store2 = Store(tmp_path / "state2.db")
    store2.initialize(task="prudential_life", metric_name="QWK", direction="maximize")
    store2.register_baseline({"primary_metric": 0.655, "mean_metric": 0.655, "fold_std": 0.005}, 0.654, 2)
    search2 = SearchConfig(islands=2, stage1_margin=0.08, island_top_k=3, ensemble_min_gain=0.0003)

    def run_max_job(track_id, parent_id, score, *, action="seed"):
        store2.enqueue_work_orders(None, [
            {"action": action, "track_id": track_id, "parent_id": parent_id, "goal": f"goal {score}"},
        ])
        state, jid, _ = store2.claim_work_order_and_reserve(50, 50)
        assert state == "reserved"
        with store2.connection() as conn:
            gen = conn.execute("SELECT generation FROM islands WHERE id=?", (track_id,)).fetchone()[0]
        route = {"island": track_id, "generation": gen, "parent_id": parent_id,
                 "partner_id": None, "tier": "main", "reason": action}
        hyp = {"hypothesis": f"h{score}", "rationale": "r", "axis": "model", "expected_slice_impact": "all"}
        meta = {"input_tokens": 1, "output_tokens": 1, "cost_usd": 0.0, "simulated": True}
        store2.enqueue(jid, route, f"s{jid}.py", hyp, meta, None)
        job = store2.claim()
        res = {"status": "evaluated", "primary_metric": score, "mean_metric": score, "fold_std": 0.005}
        return jid, record_result(store2, job, res, search2, Direction.MAXIMIZE)

    j_seed, r_seed = run_max_job(0, 1, 0.635, action="seed")
    assert r_seed["accepted"] is True and r_seed["disposition"] == "keep_grace"
    with store2.connection() as conn:
        p_seed = conn.execute("SELECT id FROM programs WHERE job_id=?", (j_seed,)).fetchone()[0]
    j_deep, r_deep = run_max_job(0, p_seed, 0.648, action="deepen")
    assert r_deep["accepted"] is True and r_deep["disposition"] == "keep"
    with store2.connection() as conn:
        p_deep = conn.execute("SELECT id FROM programs WHERE job_id=?", (j_deep,)).fetchone()[0]
        tr0_after = conn.execute("SELECT * FROM islands WHERE id=0").fetchone()
        assert tr0_after["grace_remaining"] == 0 and tr0_after["stagnation"] == 0
    # After grace expires, continuing to beat the track's own champion (0.652 > 0.648) is still accepted via Path 2!
    _, r_deep2 = run_max_job(0, p_deep, 0.652, action="deepen")
    assert r_deep2["accepted"] is True and r_deep2["disposition"] == "keep"
    # Catastrophic seed below baseline - stage1_margin (0.50 < 0.575) is reverted!
    _, r_cat = run_max_job(1, 1, 0.50, action="seed")
    assert r_cat["accepted"] is False and r_cat["disposition"] == "revert"


def test_evaluate_ensemble_admission_with_real_taxi_task(tmp_path, prepared):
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
        store.register_baseline({"primary_metric": m_base, "mean_metric": m_base, "fold_std": 0.0}, m_base, 2)

        # Seed track 0 with champion A.
        (tmp_path / "evaluations/1").mkdir(parents=True)
        np.save(tmp_path / "evaluations/1/oof_preds.npy", oof_a, allow_pickle=False)
        with store.connection(write=True) as conn:
            conn.execute("INSERT INTO jobs(state, island, generation, parent_id, status, accepted) VALUES ('done', 0, 0, 1, 'evaluated', 1)")
            conn.execute(
                """INSERT INTO programs(job_id, island, generation, parent_id, solution_path, oof_path,
                   primary_metric, mean_metric, fold_std, objective, accepted, active)
                   VALUES (1, 0, 0, 1, 's1.py', 'evaluations/1/oof_preds.npy', ?, ?, 0.0, ?, 1, 1)""",
                (m_a, m_a, m_a),
            )
            conn.execute("INSERT INTO jobs(state, island, generation, parent_id) VALUES ('running', 0, 0, 2)")
            job_b = conn.execute("SELECT * FROM jobs WHERE id=2").fetchone()
        (tmp_path / "evaluations/2").mkdir(parents=True)
        np.save(tmp_path / "evaluations/2/oof_preds.npy", oof_b, allow_pickle=False)

        search = SearchConfig(islands=2, ensemble_min_gain=0.0003)
        gain = evaluate_ensemble_admission(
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
