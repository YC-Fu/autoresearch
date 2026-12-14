"""Database ledger, round claiming, and sandbox staging tests for v5."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from autoresearch.config import SearchConfig
from autoresearch.db import Store
from autoresearch.evaluator import adjudicate_ledger_entry
from autoresearch.sandbox import capture_sandbox, create_sandbox, validate_hypothesis


def test_store_claim_next_round_and_global_lessons(tmp_path: Path):
    store = Store(tmp_path / "state.db")
    store.initialize(task="prudential_life", metric_name="QWK", direction="maximize")
    p1 = store.register_baseline(
        {"primary_metric": 0.50, "mean_metric": 0.50, "fold_std": 0.01, "overfit_gap": 0.01},
        0.50,
    )
    with store.connection(write=True) as conn:
        conn.execute("INSERT INTO jobs(id, parent_id, branch, action, state) VALUES (99, ?, 'b2', 'branch', 'done')", (p1,))
        conn.execute(
            """INSERT INTO programs(job_id, parent_id, branch, solution_path, oof_path, diagnostics_path,
               primary_metric, mean_metric, fold_std, overfit_gap, objective, accepted)
               VALUES (99, ?, 'b2', 'p2.py', 'p2.npy', 'p2.json', 0.55, 0.55, 0.01, 0.01, 0.55, 1)""",
            (p1,),
        )
        p2 = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
    store.upsert_branch(
        name="b1", family="lightgbm", strategy="LGBM", priority=2,
        next_parent_id=p1, next_partner_id=p2, next_action="synthesize", next_directive="Try partner features",
    )
    store.upsert_branch(name="b2", family="catboost", strategy="CatBoost", priority=1)

    status1, job1, assign1 = store.claim_next_round(10, 4)
    assert status1 == "reserved" and job1 is not None and assign1 is not None
    assert assign1["branch"] == "b1"
    assert assign1["partner_id"] == p2
    assert assign1["action"] == "synthesize"
    # One-shot directive/partner cleared after claim
    b1_after = [b for b in store.branches(active_only=True) if b["name"] == "b1"][0]
    assert b1_after["next_partner_id"] is None
    assert b1_after["next_directive"] is None

    status2, job2, assign2 = store.claim_next_round(10, 4)
    assert status2 == "reserved" and job2 is not None and assign2 is not None
    assert assign2["branch"] == "b2"

    store.replace_global_lessons(None, [f"L{i}" for i in range(10)])
    assert len(store.global_lessons()) == 6


def test_adjudicate_ledger_entry():
    search = SearchConfig(max_evaluations=10, num_agents=2, num_evaluators=2)
    outcome, reason = adjudicate_ledger_entry(
        status="evaluated", within_floor=True, beats_global=True,
        signed_delta=0.05, ensemble_gain=None, overfit_gap=0.01,
        error_text=None, search=search,
    )
    assert (outcome, reason) == ("win", "new_best")

    outcome2, reason2 = adjudicate_ledger_entry(
        status="evaluated", within_floor=True, beats_global=False,
        signed_delta=-0.01, ensemble_gain=None, overfit_gap=0.01,
        error_text=None, search=search,
    )
    assert (outcome2, reason2) == ("dead_end", "regressed")

    outcome3, reason3 = adjudicate_ledger_entry(
        status="evaluated", within_floor=True, beats_global=False,
        signed_delta=0.01, ensemble_gain=None, overfit_gap=0.25,
        error_text=None, search=search,
    )
    assert (outcome3, reason3) == ("dead_end", "severe_overfit")


def test_sandbox_mounts_eda_partner_ensemble_ref_and_captures(tmp_path: Path):
    sample_dir = tmp_path / "sample"
    sample_dir.mkdir()
    (sample_dir / "train.pkl").write_bytes(b"stub")
    program_md = tmp_path / "program.md"
    program_md.write_text("# Program\n")
    parent_sol = tmp_path / "parent.py"
    parent_sol.write_text("x = 1\n")
    partner_sol = tmp_path / "partner.py"
    partner_sol.write_text("y = 2\n")
    ens_ref_sol = tmp_path / "ens_ref.py"
    ens_ref_sol.write_text("z = 3\n")

    sandbox = tmp_path / "sb"
    frozen = create_sandbox(
        sandbox,
        parent_sol,
        "# Brief\n",
        sample_dir,
        program_md,
        eda_report_text="# Step 0 EDA\n",
        partner_solution_path=partner_sol,
        ensemble_reference_path=ens_ref_sol,
        parent_fold0_ref={"parent_id": 1, "parent_fold0_metric": 0.55},
    )
    assert (sandbox / "eda_report.md").is_file()
    assert (sandbox / "partner_solution.py").is_file()
    assert (sandbox / "ensemble_reference_solution.py").is_file()
    assert (sandbox / "parent_fold0.json").is_file()

    (sandbox / "workspace" / "solution.py").write_text("x = 2\n")
    (sandbox / "workspace" / "hypothesis.json").write_text(json.dumps({
        "hypothesis": "Add interaction",
        "rationale": "Improves BMI slice",
        "axis": "features",
        "expected_slice_impact": "Higher QWK on high BMI",
        "changes": ["Added BMI * Ins_Age"],
    }))
    captured = capture_sandbox(sandbox, parent_sol, frozen, tmp_path / "captured")
    assert captured["changes"] == ["Added BMI * Ins_Age"]
    assert (tmp_path / "captured" / "proposal.diff").is_file()

    with pytest.raises(ValueError):
        validate_hypothesis({
            "hypothesis": "Bad",
            "rationale": "Bad",
            "axis": "x",
            "expected_slice_impact": "y",
            "changes": "not-a-list",
        })
