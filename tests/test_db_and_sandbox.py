from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import numpy as np
import pytest

from autoresearch.agent_adapter import MockAgentAdapter
from autoresearch.config import ROOT, load_config
from autoresearch.db import Store, population, reset_weakest
from autoresearch.sandbox import capture_sandbox, create_sandbox


def test_wal_atomic_claims_and_queue_backpressure(tmp_path):
    store = Store(tmp_path / "state.db")
    store.initialize()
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


def test_reset_and_residual_complementarity(tmp_path):
    store = Store(tmp_path / "state.db")
    store.initialize()
    store.register_baseline({"val_rmsle": 0.6, "mean_rmsle": 0.6, "fold_std": 0.0}, 0.6, 3)
    targets = np.full(4, 100.0)
    anchor = np.array([-0.3, 0.2, -0.2, 0.3])
    payloads = [(0, 0.3, anchor), (1, 0.4, anchor * 0.8), (2, 0.5, -anchor)]
    with store.connection(write=True) as conn:
        for island, score, residuals in payloads:
            path = f"{island}.npy"
            np.save(tmp_path / path, np.expm1(np.log1p(targets) + residuals))
            job = conn.execute("INSERT INTO jobs(state) VALUES ('done') RETURNING id").fetchone()[0]
            conn.execute("""INSERT INTO programs(job_id, island, generation, solution_path, oof_path,
                         objective, accepted, active) VALUES (?, ?, 0, 'solution.py', ?, ?, 1, 1)""",
                         (job, island, path, score))
        candidates = conn.execute("SELECT * FROM programs WHERE island IS NOT NULL ORDER BY island").fetchall()
        assert store.complementary(candidates[0], candidates[1:], targets)["island"] == 2
        reset_weakest(conn, job)
        weakest = conn.execute("SELECT * FROM islands WHERE id=2").fetchone()
        assert weakest["generation"] == 1 and weakest["last_status"] == "reset"
        assert weakest["seed_id"] == candidates[0]["id"]
        assert [row["id"] for row in population(conn, weakest)] == [candidates[0]["id"]]


def test_sandbox_allowlist_and_mock_artifacts(tmp_path, prepared):
    parent = ROOT / "harness/baseline/solution.py"
    sandbox = tmp_path / "sandbox"
    config = load_config(ROOT / "configs/default.yaml", tmp_path / ".env")
    frozen = create_sandbox(sandbox, parent, "Parent program 1.\n", prepared[1])
    assert {item.name for item in sandbox.iterdir()} == {"AGENTS.md", "program.md", "round_brief.md", "data_sample", "workspace"}
    metadata = MockAgentAdapter().propose(sandbox, config.models.fast, round_id=1)
    output = tmp_path / "artifact"
    hypothesis = capture_sandbox(sandbox, parent, frozen, output)
    assert metadata.simulated and metadata.cost_usd > 0
    assert hypothesis["axis"] == "prediction_scale"
    assert "+PREDICTION_SCALE" in (output / "proposal.diff").read_text()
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
