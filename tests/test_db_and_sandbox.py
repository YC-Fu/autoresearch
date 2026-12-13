from concurrent.futures import ThreadPoolExecutor
import json
import subprocess
import sys
from threading import Barrier

import numpy as np
import pytest

from autoresearch.agent_adapter import MockAgentAdapter
from autoresearch.config import SearchConfig, load_model_spec
from autoresearch.db import Store, population, reset_weakest
from autoresearch.evaluator import record_result
from autoresearch.metrics import Direction
from autoresearch.sandbox import capture_sandbox, create_sandbox
from autoresearch.task import load_task
from tasks.pkdd15_taxi.evaluate import log_residuals


def test_wal_atomic_claims_and_queue_backpressure(tmp_path):
    store = Store(tmp_path / "state.db")
    store.initialize(task="pkdd15_taxi", metric_name="RMSLE", direction="minimize")
    assert store.reserve(30, 2) == ("reserved", 1)
    assert store.reserve(30, 2) == ("reserved", 2)
    assert store.reserve(30, 2) == ("full", None)
    with store.connection(write=True) as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        conn.execute("UPDATE jobs SET state='pending'")
        conn.executemany("INSERT INTO jobs(state) VALUES ('pending')", [()] * 22)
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
    assert sorted(claims) == list(range(1, 25))
    assert store.reserve(30, 2) == ("reserved", 25)
    store.recover()
    with store.connection() as conn:
        assert conn.execute("SELECT COUNT(*) FROM jobs WHERE state='pending'").fetchone()[0] == 24


@pytest.mark.parametrize("direction", list(Direction))
def test_reset_and_residual_complementarity(tmp_path, direction):
    store = Store(tmp_path / "state.db")
    store.initialize(task="fixture", metric_name="score", direction=direction)
    baseline = direction.sign * 0.6
    store.register_baseline({"primary_metric": baseline, "mean_metric": baseline, "fold_std": 0.0}, baseline, 3)
    targets = np.full(6, 100.0)
    # Positively correlated yet diverse residual vectors: cand2 has distinct error pattern on tail entries.
    anchor = np.array([0.4, 0.4, 0.2, 0.2, 0.0, 0.0])
    clone = anchor * 0.98
    diverse = np.array([0.0, 0.0, 0.2, 0.2, 0.4, 0.4])
    payloads = [(0, 0.3, anchor), (1, 0.31, clone), (2, 0.32, diverse)]
    with store.connection(write=True) as conn:
        for island, score, residuals in payloads:
            path = f"{island}.npy"
            np.save(tmp_path / path, np.expm1(np.log1p(targets) + residuals))
            job = conn.execute("INSERT INTO jobs(state) VALUES ('done') RETURNING id").fetchone()[0]
            conn.execute("""INSERT INTO programs(job_id, island, generation, solution_path, oof_path,
                         primary_metric, objective, accepted, active) VALUES (?, ?, 0, 'solution.py', ?, ?, ?, 1, 1)""",
                         (job, island, path, direction.sign * score, direction.sign * score))
        candidates = conn.execute("SELECT * FROM programs WHERE island IS NOT NULL ORDER BY island").fetchall()
        match = store.complementary(candidates[0], candidates[1:], lambda preds: log_residuals(targets, preds),
                                    direction, min_gain=0.01)
        assert match is not None
        assert match.program["island"] == 2
        assert 0.3 < match.weight < 0.7 and match.gain > 0.05
        assert store.complementary(candidates[0], [candidates[1]], lambda preds: log_residuals(targets, preds),
                                   direction, min_gain=0.01) is None
        assert store.complementary(candidates[0], candidates[1:], lambda preds: log_residuals(targets, preds),
                                   direction, min_gain=0.5) is None
        reset_weakest(conn, job, direction)
        weakest = conn.execute("SELECT * FROM islands WHERE id=2").fetchone()
        assert weakest["generation"] == 1 and weakest["last_status"] == "reset"
        assert weakest["seed_id"] == candidates[0]["id"]
        assert [row["id"] for row in population(conn, weakest, direction)] == [candidates[0]["id"]]

        # With clean_restart=True, reset restarts cleanly from baseline instead of cloning donor code.
        baseline_id = conn.execute("SELECT id FROM programs WHERE job_id IS NULL").fetchone()["id"]
        payload = reset_weakest(conn, job, direction, clean_restart=True)
        assert payload["clean_restart"] is True
        assert payload["seed_id"] == baseline_id
        restarted = conn.execute("SELECT * FROM islands WHERE id=?", (payload["island"],)).fetchone()
        assert restarted["seed_id"] == baseline_id and restarted["last_status"] == "reset"


def test_island_top_k_admission_and_late_rescue(tmp_path):
    store = Store(tmp_path / "state.db")
    store.initialize(task="pkdd15_taxi", metric_name="RMSLE", direction="minimize")
    store.register_baseline({"primary_metric": 0.60, "mean_metric": 0.60, "fold_std": 0.0}, 0.60, 2)
    search = SearchConfig(islands=2, island_top_k=2, reset_every=0)

    def run_job(island, generation, parent_id, score):
        _, job_id = store.reserve(20, 20)
        route = {"island": island, "generation": generation, "parent_id": parent_id,
                 "partner_id": None, "tier": "flash", "reason": "routine"}
        hyp = {"hypothesis": f"h{score}", "rationale": "r", "axis": "model", "expected_slice_impact": "all"}
        meta = {"input_tokens": 1, "output_tokens": 1, "cost_usd": 0.0, "simulated": True}
        store.enqueue(job_id, route, f"s{job_id}.py", hyp, meta, None)
        job = store.claim()
        result = {"status": "evaluated", "primary_metric": score, "mean_metric": score, "fold_std": 0.0}
        record_result(store, job, result, search, Direction.MINIMIZE)
        return job_id

    # 1. First improving program on island 0 (0.52 beats baseline 0.60)
    run_job(0, 0, 1, 0.52)
    # 2. Better improvement from baseline/parent (0.48 beats 0.52) -> enters Top-2
    run_job(0, 0, 2, 0.48)
    # 3. Stronger improvement (0.45 beats 0.48) -> enters Top-2 and evicts 0.52
    run_job(0, 0, 3, 0.45)
    # 4. Regression from parent 0.45 (0.50 worse than parent & island best) -> rejected!
    reg_job = run_job(0, 0, 4, 0.50)
    # 5. Worse than baseline (0.70) -> rejected
    run_job(0, 0, 4, 0.70)
    with store.connection() as conn:
        isl0 = conn.execute("SELECT * FROM islands WHERE id=0").fetchone()
        active_scores = [p["primary_metric"] for p in population(conn, isl0, Direction.MINIMIZE) if p["id"] != 1]
        assert active_scores == [0.45, 0.48]
        assert isl0["stagnation"] == 2  # 0.50 and 0.70 failed to beat island best 0.45
        assert conn.execute("SELECT accepted FROM jobs WHERE id=?", (reg_job,)).fetchone()[0] == 0
        # Simulate a concurrent reset on island 0 (generation -> 1, seed -> 0.45)
        conn.execute("UPDATE islands SET generation=1, seed_id=4, stagnation=0 WHERE id=0")

    # 5. Late-finishing job from generation 0 with score 0.40 beats new generation's seed (0.45) -> rescued!
    run_job(0, 0, 1, 0.40)
    # 6. Late-finishing weak job from generation 0 with score 0.50 -> stale_generation
    late_weak = run_job(0, 0, 1, 0.50)
    with store.connection() as conn:
        isl0 = conn.execute("SELECT * FROM islands WHERE id=0").fetchone()
        assert population(conn, isl0, Direction.MINIMIZE)[0]["primary_metric"] == 0.40
        assert isl0["stagnation"] == 0
        weak_row = conn.execute("SELECT accepted, result FROM jobs WHERE id=?", (late_weak,)).fetchone()
        assert weak_row["accepted"] == 0
        assert json.loads(weak_row["result"])["disposition"] == "stale_generation"

        # Donor reset with last_status='reset': late rescue preserves 'reset' until a current-gen job runs.
        conn.execute("UPDATE islands SET generation=2, seed_id=4, stagnation=0, last_status='reset' WHERE id=0")
    run_job(0, 1, 4, 0.39)
    with store.connection() as conn:
        isl0 = conn.execute("SELECT * FROM islands WHERE id=0").fetchone()
        assert population(conn, isl0, Direction.MINIMIZE)[0]["primary_metric"] == 0.39
        assert isl0["last_status"] == "reset"

        # Clean restart (seed_id=baseline): stale old-gen jobs beating baseline must NOT hijack new gen or clear 'reset'.
        conn.execute("UPDATE islands SET generation=3, seed_id=1, stagnation=0, last_status='reset' WHERE id=0")
    stale_after_clean = run_job(0, 2, 4, 0.42)
    with store.connection() as conn:
        isl0 = conn.execute("SELECT * FROM islands WHERE id=0").fetchone()
        assert [p["id"] for p in population(conn, isl0, Direction.MINIMIZE)] == [1]
        assert isl0["last_status"] == "reset"
        assert isl0["stagnation"] == 0
        stale_row = conn.execute("SELECT accepted, result FROM jobs WHERE id=?", (stale_after_clean,)).fetchone()
        assert stale_row["accepted"] == 0
        assert json.loads(stale_row["result"])["disposition"] == "stale_generation"

    # Weak sub-branch beating a weak parent but not entering island_top_k (k=2) must be rejected.
    with store.connection(write=True) as conn:
        conn.execute("UPDATE islands SET generation=0, seed_id=1, stagnation=0, last_status='evaluated' WHERE id=0")
        # Island 0 active non-seed is [0.45, 0.48]. Parent id=2 has objective 0.52 (evicted earlier).
    weak_branch = run_job(0, 0, 2, 0.50)
    with store.connection() as conn:
        assert conn.execute("SELECT accepted FROM jobs WHERE id=?", (weak_branch,)).fetchone()[0] == 0

    # Tail guard suppresses useless reset on final eval or when remaining < reset_tail_guard.
    store2 = Store(tmp_path / "tail_reset.db")
    store2.initialize(task="pkdd15_taxi", metric_name="RMSLE", direction="minimize")
    store2.register_baseline({"primary_metric": 0.60, "mean_metric": 0.60, "fold_std": 0.0}, 0.60, 2)
    tail_search = SearchConfig(islands=2, max_evaluations=6, reset_every=5)
    for idx in range(6):
        _, jid = store2.reserve(6, 6)
        route = {"island": idx % 2, "generation": 0, "parent_id": 1,
                 "partner_id": None, "tier": "flash", "reason": "routine"}
        hyp = {"hypothesis": f"h{idx}", "rationale": "r", "axis": "model", "expected_slice_impact": "all"}
        meta = {"input_tokens": 1, "output_tokens": 1, "cost_usd": 0.0, "simulated": True}
        store2.enqueue(jid, route, f"s{jid}.py", hyp, meta, None)
        job = store2.claim()
        score = 0.50 - 0.01 * idx
        record_result(store2, job, {"status": "evaluated", "primary_metric": score, "mean_metric": score, "fold_std": 0.0},
                      tail_search, Direction.MINIMIZE)
    with store2.connection() as conn:
        # At completed=5 only 1 eval remained (< reset_tail_guard=4), so reset was skipped cleanly.
        assert conn.execute("SELECT COUNT(*) FROM events WHERE kind='island_reset'").fetchone()[0] == 0


def test_cold_start_island_reservation_prevents_duplicates(tmp_path):
    store = Store(tmp_path / "state.db")
    store.initialize(task="pkdd15_taxi", metric_name="RMSLE", direction="minimize")
    store.register_baseline({"primary_metric": 0.60, "mean_metric": 0.60, "fold_std": 0.0}, 0.60, 3)

    # First 3 reservations cover islands 0, 1, 2 once each.
    ids = [store.reserve(10, 10, islands=3) for _ in range(3)]
    assert [state for state, _ in ids] == ["reserved", "reserved", "reserved"]
    with store.connection() as conn:
        assigned = [row["island"] for row in conn.execute("SELECT island FROM jobs ORDER BY id")]
    assert assigned == [0, 1, 2]

    # While all 3 cold-starts are in flight, a 4th reservation waits instead of duplicating baseline.
    assert store.reserve(10, 10, islands=3) == ("wait", None)

    # Once island 1 finishes evaluation, reservation immediately picks island 1.
    with store.connection(write=True) as conn:
        conn.execute("UPDATE jobs SET state='done' WHERE island=1")
        conn.execute("UPDATE islands SET last_status='evaluated' WHERE id=1")
    state, job4 = store.reserve(10, 10, islands=3)
    assert state == "reserved"
    with store.connection() as conn:
        assert conn.execute("SELECT island FROM jobs WHERE id=?", (job4,)).fetchone()[0] == 1

    # While island 1 now has 1 in-flight job (and islands 0, 2 are still busy), a 5th reserve waits
    # instead of fanning out a second concurrent job onto island 1.
    assert store.reserve(10, 10, islands=3) == ("wait", None)

    # Once island 0 finishes, reservation picks island 0 immediately.
    with store.connection(write=True) as conn:
        conn.execute("UPDATE jobs SET state='done' WHERE island=0")
        conn.execute("UPDATE islands SET last_status='evaluated' WHERE id=0")
    state, job5 = store.reserve(10, 10, islands=3)
    assert state == "reserved"
    with store.connection() as conn:
        assert conn.execute("SELECT island FROM jobs WHERE id=?", (job5,)).fetchone()[0] == 0

    # With max_island_lead=2, fast island 1 (total=2, slow island 2 still at total=1) can advance to 3,
    # then MUST wait once its lead reaches 2 (totals={0:2, 1:3, 2:1}).
    with store.connection(write=True) as conn:
        conn.execute("UPDATE jobs SET state='done' WHERE island=1")
    state6, job6 = store.reserve(10, 10, islands=3, max_island_lead=2)
    assert state6 == "reserved"
    with store.connection() as conn:
        assert conn.execute("SELECT island FROM jobs WHERE id=?", (job6,)).fetchone()[0] == 1
    with store.connection(write=True) as conn:
        conn.execute("UPDATE jobs SET state='done' WHERE island=1")
    # Island 1 now has total=3 while island 2 is still at total=1 (lead=2) -> must wait!
    assert store.reserve(10, 10, islands=3, max_island_lead=2) == ("wait", None)
    # As soon as slow island 2 finishes and reserves its 2nd job, min_total rises to 2 and island 1 unblocks.
    with store.connection(write=True) as conn:
        conn.execute("UPDATE jobs SET state='done' WHERE island=2")
        conn.execute("UPDATE islands SET last_status='evaluated' WHERE id=2")
    state7, job7 = store.reserve(10, 10, islands=3, max_island_lead=2)
    assert state7 == "reserved"
    with store.connection() as conn:
        assert conn.execute("SELECT island FROM jobs WHERE id=?", (job7,)).fetchone()[0] == 2
    state8, job8 = store.reserve(10, 10, islands=3, max_island_lead=2)
    assert state8 == "reserved"
    with store.connection() as conn:
        assert conn.execute("SELECT island FROM jobs WHERE id=?", (job8,)).fetchone()[0] == 1


def test_sandbox_allowlist_and_mock_artifacts(tmp_path, prepared):
    task = load_task("pkdd15_taxi")
    parent = task.baseline_solution_path
    sandbox = tmp_path / "sandbox"
    flash_model = load_model_spec("qwen4_35b_a3b")
    frozen = create_sandbox(sandbox, parent, "Parent program 1.\n", prepared[1],
                            task.program_md_path, check_script_path=task.check_script_path)
    assert {item.name for item in sandbox.iterdir()} == {
        "AGENTS.md", "program.md", "check_solution.py", "round_brief.md", "data_sample", "workspace"
    }
    # Code-only check passes and prints dev_eval RMSLE before hypothesis.json is written.
    check_code = subprocess.run([sys.executable, "check_solution.py", "--code-only"],
                                cwd=sandbox, capture_output=True, text=True)
    assert check_code.returncode == 0, check_code.stderr
    assert "OK contract:" in check_code.stdout
    assert "OK dev_eval: RMSLE=" in check_code.stdout
    # Full check fails when hypothesis.json is missing.
    check_missing_hyp = subprocess.run([sys.executable, "check_solution.py"],
                                       cwd=sandbox, capture_output=True, text=True)
    assert check_missing_hyp.returncode != 0
    assert not (sandbox / "workspace" / "__pycache__").exists()
    assert not (sandbox / "data_sample" / "__pycache__").exists()

    metadata = MockAgentAdapter(task.mock_proposal).propose(sandbox, flash_model, round_id=1)
    # Full check passes once hypothesis.json is written.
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
