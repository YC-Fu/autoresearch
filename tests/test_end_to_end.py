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
            routing_mode="standard",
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
            assert all(job["state"] == "done" and job["cost_usd"] > 0 for job in jobs)
            assert {job["status"] for job in jobs} >= {"evaluated", "stage1_pruned"}
            assert conn.execute("SELECT COUNT(*) FROM events WHERE kind='claimed'").fetchone()[0] == 3
            assert conn.execute("SELECT COUNT(*) FROM events WHERE kind='island_reset'").fetchone()[0] == 1
            if crashes:
                assert jobs[-1]["status"] == "smoke_failed"
                assert "Scripted mock candidate crash" in json.loads(jobs[-1]["result"])["error"]
        assert (run / "proposals/1/proposal.diff").stat().st_size > 0
        assert (run / "proposals/1/agent_meta.json").is_file()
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
    # Make a standalone task available through the same discovery path as pkdd15_taxi.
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
                  "last_round_diagnosis": "baseline"}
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


def test_proposal_adapter_failure_does_not_abort_campaign(tmp_path, prepared):
    data, sample, _ = prepared
    task = load_task("pkdd15_taxi")
    config = build_config(
        task="pkdd15_taxi",
        flash_model="qwen4_35b_a3b",
        pro_model="claude_opus_5_5",
        routing_mode="standard",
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

    run = tmp_path / "resilient"
    summary = run_campaign(config, run, adapter=FlakyMockAdapter(task.mock_proposal))
    assert summary["completed"] == 3
    store = Store(run / "state.db")
    with store.connection() as conn:
        jobs = list(conn.execute("SELECT id, status, smoke_error FROM jobs ORDER BY id"))
        assert jobs[0]["status"] == "smoke_failed"
        assert "Simulated 502" in jobs[0]["smoke_error"]
        assert any(j["status"] == "evaluated" for j in jobs[1:])
        belief0 = conn.execute("SELECT axis FROM beliefs WHERE job_id=1").fetchone()
        assert belief0["axis"] == "proposal_adapter"


def test_flash_first_and_flash_only_routing_modes_end_to_end(tmp_path, monkeypatch):
    registry = tmp_path / "tasks"
    task_dir = registry / "routing_example"
    (task_dir / "baseline").mkdir(parents=True)
    monkeypatch.setattr(tasks, "__file__", str(registry / "__init__.py"))
    monkeypatch.setattr(tasks, "__path__", [str(registry)])
    (task_dir / "baseline/solution.py").write_text("SCORE = 0.5\n")
    (task_dir / "program.md").write_text("# Routing mode test\n")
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
                  "expected_slice_impact": "all", "last_round_diagnosis": "none"}
    # Round 1 beats baseline (0.6), all subsequent rounds stagnate (0.55) to exercise cooldown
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
    # 1 island, stagnation_threshold=2, pro_cooldown=2, 8 evals:
    # R1: cold_start (pro, improves best -> stag=0)
    # R2: routine (flash, stag->1)
    # R3: routine (flash, stag->2)
    # R4: stagnation (pro, stag->3)
    # R5: routine (flash cooldown 1, stag->4)
    # R6: routine (flash cooldown 2, stag->5)
    # R7: stagnation (pro, stag->6)
    # R8: routine (flash cooldown 1, stag->7)
    flash_first_cfg = Config(
        task="routing_example",
        models=ModelsConfig(flash=flash_model, pro=pro_model),
        search=SearchConfig(
            islands=1,
            max_evaluations=8,
            num_agents=1,
            num_evaluators=1,
            reset_every=0,
            stagnation_threshold=2,
            routing_mode="flash_first",
            pro_cooldown=2,
        ),
        ablation=AblationConfig(),
        execution=ExecutionConfig(prepared_dir=str(data), sample_dir=str(sample)),
    )
    run_ff = tmp_path / "flash_first"
    run_campaign(flash_first_cfg, run_ff, adapter=MockAgentAdapter(task.mock_proposal))
    assert "routing=flash_first" in (run_ff / "campaign.log").read_text()
    with Store(run_ff / "state.db").connection() as conn:
        routes = [(r["tier"], r["reason"]) for r in conn.execute("SELECT tier, reason FROM jobs ORDER BY id")]
    assert routes == [
        ("pro", "cold_start"),
        ("flash", "routine"),
        ("flash", "routine"),
        ("pro", "stagnation"),
        ("flash", "routine"),
        ("flash", "routine"),
        ("pro", "stagnation"),
        ("flash", "routine"),
    ]

    # Same setup in flash_only works with pro=None, never calls pro, and preserves real reasons
    flash_only_cfg = replace(
        flash_first_cfg,
        models=ModelsConfig(flash=flash_model, pro=None),
        search=replace(flash_first_cfg.search, routing_mode="flash_only"),
    )
    run_fo = tmp_path / "flash_only"
    run_campaign(flash_only_cfg, run_fo, adapter=MockAgentAdapter(task.mock_proposal))
    assert "routing=flash_only" in (run_fo / "campaign.log").read_text()
    with Store(run_fo / "state.db").connection() as conn:
        routes_fo = [(r["tier"], r["reason"]) for r in conn.execute("SELECT tier, reason FROM jobs ORDER BY id")]
    assert all(tier == "flash" for tier, _ in routes_fo)
    assert [reason for _, reason in routes_fo] == [reason for _, reason in routes]


def test_final_test_allow_incomplete_exports_while_locked(tmp_path, prepared):
    import fcntl

    data, sample, private = prepared
    task = load_task("pkdd15_taxi")
    config = build_config(
        task="pkdd15_taxi",
        flash_model="qwen4_35b_a3b",
        pro_model="claude_opus_5_5",
        routing_mode="standard",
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

    # Simulate an in-progress campaign whose target max_evaluations exceeds completed jobs.
    manifest_path = run / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["config"]["search"]["max_evaluations"] = 10
    manifest_path.write_text(json.dumps(manifest))

    with pytest.raises(ValueError, match="Finish the campaign"):
        final_test(run, None, private)

    # Holding the campaign lock must not block allow_incomplete live snapshot export.
    with (run / ".campaign.lock").open("a") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        report = final_test(run, None, private, ensemble=True, allow_incomplete=True)
    assert report["mode"] == "ensemble"
    assert report["completed_evaluations"] == 1
    assert report["target_evaluations"] == 10
    assert (run / "final_eval/submission.csv").is_file()
