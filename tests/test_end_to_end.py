import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import tasks
from PIL import Image

from autoresearch.agent_adapter import MockAgentAdapter
from autoresearch.config import (
    AblationConfig,
    Config,
    ExecutionConfig,
    ModelsConfig,
    SearchConfig,
    build_config,
    load_model_spec,
)
from autoresearch.db import Store
from autoresearch.main import run_campaign
from autoresearch.task import load_task
from tasks.pkdd15_taxi.prepare_data import elapsed_time
from scripts.analyze import analyze, campaign
from scripts.final_test import final_test


def test_mock_campaigns_and_exports(tmp_path, prepared):
    data, sample, private = prepared
    task = load_task("pkdd15_taxi")
    runs = []
    for name, workers, crashes in [("serial", 1, ()), ("parallel", 2, (3,))]:
        config = build_config(
            task="pkdd15_taxi",
            flash_model="qwen4_35b_a3b",
            pro_model="claude_opus_5_5",
            pro_coding=True,
            islands=3,
            num_agents=workers,
            num_evaluators=workers,
            max_evaluations=3,
            reset_every=2,
            prepared_dir=str(data),
            sample_dir=str(sample),
            env_path=tmp_path / ".env",
        )
        adapter = MockAgentAdapter(task.mock_proposal, crashes)
        run = tmp_path / name
        summary = run_campaign(config, run, adapter=adapter)
        assert summary["completed"] == 3
        assert summary["task"] == "pkdd15_taxi" and summary["direction"] == "minimize"
        assert summary["metric_name"] == "RMSLE"
        assert summary["winner_metric"] <= summary["baseline_metric"]
        assert run_campaign(config, run, adapter=adapter) == summary
        store = Store(run / "state.db")
        with store.connection() as conn:
            jobs = list(conn.execute("SELECT * FROM jobs ORDER BY id"))
            plans = list(conn.execute("SELECT * FROM plans ORDER BY id"))
            assert all(job["state"] == "done" and job["cost_usd"] > 0 for job in jobs)
            assert len(plans) == 1 and plans[0]["trigger"] == "initial" and plans[0]["tier"] == "pro"
            assert plans[0]["status"] == "ok" and plans[0]["cost_usd"] > 0
            assert {job["status"] for job in jobs} >= {"evaluated", "stage1_pruned"}
            assert conn.execute("SELECT COUNT(*) FROM events WHERE kind='claimed'").fetchone()[0] == 3
            assert conn.execute("SELECT COUNT(*) FROM events WHERE kind='island_reset'").fetchone()[0] == 1
            if crashes:
                assert jobs[-1]["status"] == "smoke_failed"
                assert "Scripted mock candidate crash" in json.loads(jobs[-1]["result"])["error"]
        assert "## Research plan & advisor guidance" in (run / "proposals/1/round_brief.md").read_text()
        assert (run / "proposals/1/proposal.diff").stat().st_size > 0
        assert (run / "proposals/1/agent_meta.json").is_file()
        assert (run / "plans/1_initial/plan_meta.json").is_file()
        assert (run / "campaign.log").is_file() and "DONE exp=" in (run / "campaign.log").read_text()
        assert not list((run / "scratch").iterdir())
        runs.append(run)

    final = final_test(runs[0], tmp_path / "raw", private)
    submission_path = runs[0] / "final_eval/submission.csv"
    submission = pd.read_csv(submission_path)
    test = pd.read_pickle(private / "test.pkl")
    assert final["mode"] == "single"
    assert final["rows"] == len(test) and final["primary_metric"] > 0
    assert list(submission.columns) == ["TRIP_ID", "TRAVEL_TIME"]
    assert submission["TRIP_ID"].tolist() == test["TRIP_ID"].tolist()
    assert (submission["TRAVEL_TIME"] >= elapsed_time(test)).all()
    assert (runs[0] / "final_eval/metrics.json").is_file()

    ens = final_test(runs[0], tmp_path / "raw", private, ensemble=True)
    ens_sub = pd.read_csv(submission_path)
    assert ens["mode"] == "ensemble"
    assert ens["rows"] == len(test) and ens["primary_metric"] > 0
    assert ens["ensemble_oof_metric"] <= ens["single_winner_oof_metric"] + 1e-12
    assert pytest.approx(sum(m["weight"] for m in ens["members"]), abs=1e-4) == 1.0
    assert (ens_sub["TRAVEL_TIME"] >= elapsed_time(test)).all()

    output = analyze(runs)
    for name in ("best_metric", "island_evolution", "model_cost", "ablation_comparison"):
        path = output / f"{name}.png"
        assert path.stat().st_size > 1000
        with Image.open(path) as image:
            image.verify()
    assert "验证指标为 RMSLE（越低越好）" in (output / "summary.md").read_text()

    manifest = runs[0] / "manifest.json"
    frozen = json.loads(manifest.read_text())
    manifest.write_text(json.dumps({**frozen, "task_hashes": None}))
    with pytest.raises(ValueError, match="frozen task hashes"):
        final_test(runs[0], tmp_path / "raw", private)
    frozen["task_hashes"]["evaluate.py"] = "tampered"
    manifest.write_text(json.dumps(frozen))
    with pytest.raises(ValueError, match="integrity check failed"):
        final_test(runs[0], tmp_path / "raw", private)


def test_independent_maximize_task_runs_all_hooks(tmp_path, monkeypatch):
    registry = tmp_path / "tasks"
    task_dir = registry / "auc_example"
    (task_dir / "baseline").mkdir(parents=True)
    monkeypatch.setattr(tasks, "__file__", str(registry / "__init__.py"))
    monkeypatch.setattr(tasks, "__path__", [str(registry)])
    (task_dir / "baseline/solution.py").write_text("SCORE = 0.7\n")
    (task_dir / "program.md").write_text("# Example validation task\n")
    (task_dir / "__init__.py").write_text('''
import json

import numpy as np

metric_name = "AUC"
direction = "maximize"


def load_validation(prepared_dir):
    return np.load(prepared_dir / "labels.npy", allow_pickle=False)


def score(solution):
    return float(solution.read_text().split("=")[1])


def evaluate(solution, data, output_dir, *, prune_stage1=None, **kwargs):
    value = score(solution)
    if prune_stage1 is not None and prune_stage1(value):
        return {"status": "stage1_pruned", "stage1_metric": value}
    output_dir.mkdir(exist_ok=True)
    report = {"primary_metric": value, "mean_metric": value, "fold_std": 0.0, "fold_metrics": [value]}
    (output_dir / "diagnostics.json").write_text(json.dumps(report))
    np.save(output_dir / "oof_preds.npy", np.full_like(data, value), allow_pickle=False)
    return {"status": "evaluated", **report}


def smoke_test(solution, sample_dir, **kwargs):
    assert (sample_dir / "examples/input.csv").is_file()
    assert 0 <= score(solution) <= 1


def compute_residuals(data, predictions):
    return predictions - data


def final_test(solution, prepared_dir, output_dir, **kwargs):
    (output_dir / "holdout.txt").write_text(str(score(solution)))
    return {"primary_metric": score(solution)}


def mock_proposal(code, brief, round_id):
    assert "Parent validation AUC" in brief
    hypothesis = {"hypothesis": "new model", "axis": "model", "expected_slice_impact": "all rows",
                  "rationale": "baseline"}
    return f"SCORE = {[0.4, 0.9, 0.8][round_id - 1]}\\n", hypothesis
''')
    data, sample, run = [tmp_path / name for name in ("data", "sample", "run")]
    data.mkdir()
    np.save(data / "labels.npy", [0.0, 1.0], allow_pickle=False)
    (sample / "examples").mkdir(parents=True)
    (sample / "examples/input.csv").write_text("value\n1\n")
    config = Config(
        task="auc_example",
        models=ModelsConfig(flash=load_model_spec("qwen4_35b_a3b"), pro=load_model_spec("claude_opus_5_5")),
        search=SearchConfig(islands=1, max_evaluations=3, num_agents=1, num_evaluators=1),
        ablation=AblationConfig(),
        execution=ExecutionConfig(prepared_dir=str(data), sample_dir=str(sample)),
    )
    task = load_task("auc_example")
    summary = run_campaign(config, run, adapter=MockAgentAdapter(task.mock_proposal))
    assert summary["baseline_metric"] == 0.7
    assert summary["winner_metric"] == 0.9
    result = campaign(run)
    assert [job["status"] for job in result["jobs"]] == ["stage1_pruned", "evaluated", "evaluated"]
    assert result["best"].tolist() == [0.7, 0.7, 0.9, 0.9]
    assert final_test(run, tmp_path / "raw", tmp_path / "private")["primary_metric"] == 0.9
    assert (run / "final_eval/holdout.txt").read_text() == "0.9"
    assert "验证指标为 AUC（越高越好）" in (analyze([run]) / "summary.md").read_text()


def test_proposal_and_planner_failures_do_not_abort_campaign(tmp_path, prepared):
    data, sample, _ = prepared
    task = load_task("pkdd15_taxi")
    config = build_config(
        task="pkdd15_taxi",
        flash_model="qwen4_35b_a3b",
        pro_model="claude_opus_5_5",
        islands=2,
        num_agents=1,
        num_evaluators=1,
        max_evaluations=3,
        reset_every=0,
        prepared_dir=str(data),
        sample_dir=str(sample),
        env_path=tmp_path / ".env",
    )

    class FlakyMockAdapter(MockAgentAdapter):
        def propose(self, sandbox, model, *, round_id, trace_dir=None):
            if round_id == 1:
                raise RuntimeError("Simulated 502 upstream gateway error")
            return super().propose(sandbox, model, round_id=round_id, trace_dir=trace_dir)

        def plan(self, prompt, model, *, system_prompt, trace_dir=None):
            raise RuntimeError("Simulated planner failure")

    run = tmp_path / "resilient"
    summary = run_campaign(config, run, adapter=FlakyMockAdapter(task.mock_proposal))
    assert summary["completed"] == 3
    store = Store(run / "state.db")
    with store.connection() as conn:
        jobs = list(conn.execute("SELECT id, status, smoke_error FROM jobs ORDER BY id"))
        plans = list(conn.execute("SELECT trigger, status, error FROM plans ORDER BY id"))
        assert len(plans) == 1 and plans[0]["status"] == "failed" and "Simulated planner" in plans[0]["error"]
        assert jobs[0]["status"] == "smoke_failed"
        assert "Simulated 502" in jobs[0]["smoke_error"]
        assert any(j["status"] == "evaluated" for j in jobs[1:])
        belief0 = conn.execute("SELECT axis FROM beliefs WHERE job_id=1").fetchone()
        assert belief0["axis"] == "proposal_adapter"


def test_planning_replanning_pro_coding_and_no_planning_end_to_end(tmp_path, monkeypatch):
    registry = tmp_path / "tasks"
    task_dir = registry / "routing_example"
    (task_dir / "baseline").mkdir(parents=True)
    monkeypatch.setattr(tasks, "__file__", str(registry / "__init__.py"))
    monkeypatch.setattr(tasks, "__path__", [str(registry)])
    (task_dir / "baseline/solution.py").write_text("SCORE = 0.5\n")
    (task_dir / "program.md").write_text("# Planning and routing test\n")
    (task_dir / "__init__.py").write_text('''
import json
import numpy as np

metric_name = "ACC"
direction = "maximize"

def load_validation(prepared_dir):
    return np.load(prepared_dir / "labels.npy", allow_pickle=False)

def score(solution):
    return float(solution.read_text().split("=")[1])

def evaluate(solution, data, output_dir, *, prune_stage1=None, **kwargs):
    value = score(solution)
    output_dir.mkdir(exist_ok=True)
    report = {"primary_metric": value, "mean_metric": value, "fold_std": 0.0, "fold_metrics": [value]}
    (output_dir / "diagnostics.json").write_text(json.dumps(report))
    np.save(output_dir / "oof_preds.npy", np.full_like(data, value), allow_pickle=False)
    return {"status": "evaluated", **report}

def smoke_test(solution, sample_dir, **kwargs):
    assert 0 <= score(solution) <= 1

def compute_residuals(data, predictions):
    return predictions - data

def final_test(solution, prepared_dir, output_dir, **kwargs):
    return {"primary_metric": score(solution)}

def mock_proposal(code, brief, round_id):
    hypothesis = {"hypothesis": f"attempt {round_id}", "axis": "tune",
                  "expected_slice_impact": "all", "rationale": "testing"}
    # Round 1 beats baseline (0.6), all subsequent rounds stagnate (0.55) to trigger replanning & pro_coding cap.
    val = 0.6 if round_id == 1 else 0.55
    return f"SCORE = {val}\\n", hypothesis
''')
    data, sample = tmp_path / "data", tmp_path / "sample"
    data.mkdir()
    sample.mkdir()
    np.save(data / "labels.npy", [0.0, 1.0], allow_pickle=False)

    flash_model = load_model_spec("qwen4_35b_a3b")
    pro_model = load_model_spec("claude_opus_5_5")
    task = load_task("routing_example")

    # 1. Default Pro-Advisor + Flash-only coding over 14 evals (replan_cooldown=8, tail_guard=4):
    #    - Plan #1 at completed=0 (initial, tier=pro)
    #    - Plan #2 at completed=8 (stagnation, tier=pro)
    #    - No Plan #3 at completed=11..14 due to tail guard / cooldown
    #    - All 14 coding jobs run on flash!
    adv_cfg = Config(
        task="routing_example",
        models=ModelsConfig(flash=flash_model, pro=pro_model),
        search=SearchConfig(
            islands=1, max_evaluations=14, num_agents=1, num_evaluators=1,
            pro_coding=False, reset_every=0, stagnation_threshold=4,
        ),
        ablation=AblationConfig(),
        execution=ExecutionConfig(prepared_dir=str(data), sample_dir=str(sample)),
    )
    run_adv = tmp_path / "pro_advisor"
    run_campaign(adv_cfg, run_adv, adapter=MockAgentAdapter(task.mock_proposal))
    assert "planning=on(pro) pro_coding=off" in (run_adv / "campaign.log").read_text()
    with Store(run_adv / "state.db").connection() as conn:
        plans_adv = [(r["trigger"], r["at_completed"], r["tier"], r["status"])
                     for r in conn.execute("SELECT trigger, at_completed, tier, status FROM plans ORDER BY id")]
        routes_adv = [(r["tier"], r["reason"]) for r in conn.execute("SELECT tier, reason FROM jobs ORDER BY id")]
    assert plans_adv == [("initial", 0, "pro", "ok"), ("stagnation", 8, "pro", "ok")]
    assert all(tier == "flash" for tier, _ in routes_adv)
    # Brief for job 9 (after replan at completed=8) should carry plan #2!
    assert "plan #2, trigger=stagnation" in (run_adv / "proposals/9/round_brief.md").read_text()

    # 2. --pro-coding + --no-planning over 14 evals (pure rule-driven escalation):
    #    R1: cold_start (stag=0) -> pro, improves best (stag=0)
    #    R2..R5: stag 0..3 -> routine (flash)
    #    R6: stag=4 (4%4==0) -> stagnation -> pro
    #    R7..R9: routine (flash)
    #    R10: stag=8 (8%4==0) -> stagnation -> pro
    #    R11..R13: routine (flash)
    #    R14: stag=12 (12%4==0) -> stagnation -> pro
    #    Plans: 0 rows (planning disabled).
    pc_cfg = Config(
        task="routing_example",
        models=ModelsConfig(flash=flash_model, pro=pro_model),
        search=SearchConfig(
            islands=1, max_evaluations=14, num_agents=1, num_evaluators=1,
            pro_coding=True, reset_every=0, stagnation_threshold=4,
        ),
        ablation=AblationConfig(enable_planning=False),
        execution=ExecutionConfig(prepared_dir=str(data), sample_dir=str(sample)),
    )
    run_pc = tmp_path / "pro_coding_no_plan"
    run_campaign(pc_cfg, run_pc, adapter=MockAgentAdapter(task.mock_proposal))
    assert "planning=off pro_coding=on" in (run_pc / "campaign.log").read_text()
    with Store(run_pc / "state.db").connection() as conn:
        plans_pc = list(conn.execute("SELECT * FROM plans"))
        routes_pc = [(r["tier"], r["reason"]) for r in conn.execute("SELECT tier, reason FROM jobs ORDER BY id")]
    assert plans_pc == []
    assert "## Research plan & advisor guidance" not in (run_pc / "proposals/1/round_brief.md").read_text()
    assert sum(1 for tier, _ in routes_pc if tier == "pro") == 4
    assert routes_pc[0] == ("pro", "cold_start")
    assert routes_pc[5] == ("pro", "stagnation")
    assert routes_pc[9] == ("pro", "stagnation")
    assert routes_pc[13] == ("pro", "stagnation")


def test_final_test_allow_incomplete_exports_while_locked(tmp_path, prepared):
    import fcntl

    data, sample, private = prepared
    task = load_task("pkdd15_taxi")
    config = build_config(
        task="pkdd15_taxi",
        flash_model="qwen4_35b_a3b",
        pro_model="claude_opus_5_5",
        islands=1,
        num_agents=1,
        num_evaluators=1,
        max_evaluations=1,
        reset_every=0,
        prepared_dir=str(data),
        sample_dir=str(sample),
        env_path=tmp_path / ".env",
    )
    run = tmp_path / "incomplete"
    run_campaign(config, run, adapter=MockAgentAdapter(task.mock_proposal))

    manifest_path = run / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["config"]["search"]["max_evaluations"] = 10
    manifest_path.write_text(json.dumps(manifest))

    with pytest.raises(ValueError, match="Finish the campaign"):
        final_test(run, None, private)

    with (run / ".campaign.lock").open("a") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        report = final_test(run, None, private, ensemble=True, allow_incomplete=True)
    assert report["mode"] == "ensemble"
    assert report["completed_evaluations"] == 1
    assert report["target_evaluations"] == 10
    assert (run / "final_eval/submission.csv").is_file()
