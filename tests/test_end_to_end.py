import json

import numpy as np
import pandas as pd
import pytest
import tasks
from PIL import Image

from autoresearch.agent_adapter import MockAgentAdapter, ProviderQuotaError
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
            model="qwen4_35b_a3b",
            director_model="claude_opus_5_5",
            num_agents=workers,
            num_evaluators=workers,
            max_evaluations=3,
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
            assert len(plans) >= 2 and plans[0]["trigger"] == "opening" and plans[0]["tier"] == "director"
            assert plans[0]["status"] == "ok" and plans[0]["cost_usd"] > 0
            assert {job["status"] for job in jobs} >= {"evaluated", "stage1_pruned"}
            assert conn.execute("SELECT COUNT(*) FROM events WHERE kind='claimed'").fetchone()[0] == 3
            if crashes:
                assert jobs[-1]["status"] == "smoke_failed"
                assert "Scripted mock candidate crash" in json.loads(jobs[-1]["result"])["error"]
        assert "## Mission" in (run / "proposals/1/round_brief.md").read_text()
        assert (run / "proposals/1/proposal.diff").stat().st_size > 0
        assert (run / "proposals/1/agent_meta.json").is_file()
        assert (run / "plans/001_opening/plan_meta.json").is_file()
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
    for name in ("best_metric", "branch_evolution", "model_cost", "ablation_comparison"):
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
    assert "Metric: `AUC` (maximize)" in brief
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
        models=ModelsConfig(main=load_model_spec("qwen4_35b_a3b"), director=load_model_spec("claude_opus_5_5")),
        search=SearchConfig(max_evaluations=3, num_agents=1, num_evaluators=1),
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


def test_proposal_and_director_failures_use_instant_fallback(tmp_path, prepared):
    data, sample, _ = prepared
    task = load_task("pkdd15_taxi")
    config = build_config(
        task="pkdd15_taxi",
        model="qwen4_35b_a3b",
        director_model="claude_opus_5_5",
        num_agents=1,
        num_evaluators=1,
        max_evaluations=3,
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
            raise RuntimeError("Simulated director failure")

    run = tmp_path / "resilient"
    summary = run_campaign(config, run, adapter=FlakyMockAdapter(task.mock_proposal))
    assert summary["completed"] == 3
    store = Store(run / "state.db")
    with store.connection() as conn:
        jobs = list(conn.execute("SELECT id, status, smoke_error FROM jobs ORDER BY id"))
        plans = list(conn.execute("SELECT trigger, status, error FROM plans ORDER BY id"))
        assert len(plans) == 3
        assert all(p["status"] == "failed" and "Simulated director" in p["error"] for p in plans)
        assert jobs[0]["status"] == "smoke_failed"
        assert "Simulated 502" in jobs[0]["smoke_error"]
        assert any(j["status"] == "evaluated" for j in jobs[1:])
        belief0 = conn.execute("SELECT axis FROM beliefs WHERE job_id=1").fetchone()
        assert belief0["axis"] == "proposal_adapter"


def test_provider_quota_error_aborts_campaign_without_burning_budget(tmp_path, prepared):
    data, sample, _ = prepared
    task = load_task("pkdd15_taxi")
    config = build_config(
        task="pkdd15_taxi",
        model="qwen4_35b_a3b",
        num_agents=1,
        num_evaluators=1,
        max_evaluations=5,
        prepared_dir=str(data),
        sample_dir=str(sample),
        env_path=tmp_path / ".env",
    )

    class QuotaProposeAdapter(MockAgentAdapter):
        def propose(self, sandbox, model, *, round_id, trace_dir=None):
            raise ProviderQuotaError("429 insufficient_quota")

    run_p = tmp_path / "quota_propose"
    with pytest.raises(ProviderQuotaError, match="insufficient_quota"):
        run_campaign(config, run_p, adapter=QuotaProposeAdapter(task.mock_proposal))
    with Store(run_p / "state.db").connection() as conn:
        assert conn.execute("SELECT COUNT(*) FROM jobs WHERE state='done'").fetchone()[0] == 0

    class QuotaPlanAdapter(MockAgentAdapter):
        def plan(self, prompt, model, *, system_prompt, trace_dir=None):
            raise ProviderQuotaError("401 invalid_api_key")

    run_d = tmp_path / "quota_plan"
    with pytest.raises(ProviderQuotaError, match="invalid_api_key"):
        run_campaign(config, run_d, adapter=QuotaPlanAdapter(task.mock_proposal))
    with Store(run_d / "state.db").connection() as conn:
        assert conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 0


def test_director_phases_and_no_planning_end_to_end(tmp_path, monkeypatch):
    registry = tmp_path / "tasks"
    task_dir = registry / "portfolio_example"
    (task_dir / "baseline").mkdir(parents=True)
    monkeypatch.setattr(tasks, "__file__", str(registry / "__init__.py"))
    monkeypatch.setattr(tasks, "__path__", [str(registry)])
    (task_dir / "baseline/solution.py").write_text("SCORE = 0.5\n")
    (task_dir / "program.md").write_text("# Portfolio lifecycle test\n")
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
    val = min(0.95, 0.55 + 0.04 * round_id)
    return f"SCORE = {val:.2f}\\n", hypothesis
''')
    data, sample = tmp_path / "data", tmp_path / "sample"
    data.mkdir()
    sample.mkdir()
    np.save(data / "labels.npy", [0.0, 1.0], allow_pickle=False)

    main_model = load_model_spec("gpt62_sol_high")
    task = load_task("portfolio_example")

    # 1. Single-model Pro-only Tree Director across opening -> adaptive -> endgame (evals=8, agents=2, evaluators=2).
    cfg = Config(
        task="portfolio_example",
        models=ModelsConfig(main=main_model, director=None),
        search=SearchConfig(max_evaluations=8, num_agents=2, num_evaluators=2),
        ablation=AblationConfig(),
        execution=ExecutionConfig(prepared_dir=str(data), sample_dir=str(sample)),
    )
    run_dir = tmp_path / "pro_only"
    summary = run_campaign(cfg, run_dir, adapter=MockAgentAdapter(task.mock_proposal))
    assert summary["completed"] == 8
    assert "director=on(main)" in (run_dir / "campaign.log").read_text()
    with Store(run_dir / "state.db").connection() as conn:
        triggers = [r["trigger"] for r in conn.execute("SELECT trigger FROM plans ORDER BY id")]
        actions = [r["action"] for r in conn.execute("SELECT action FROM jobs ORDER BY id")]
    assert triggers[0] == "opening"
    assert "adaptive" in triggers
    assert "endgame" in triggers
    assert actions[:2] == ["branch", "branch"]
    assert "iterate" in actions

    # 2. --no-planning uses zero LLM Director calls and runs deterministic fallback cleanly.
    no_plan_cfg = Config(
        task="portfolio_example",
        models=ModelsConfig(main=main_model, director=None),
        search=SearchConfig(max_evaluations=6, num_agents=2, num_evaluators=2),
        ablation=AblationConfig(enable_planning=False),
        execution=ExecutionConfig(prepared_dir=str(data), sample_dir=str(sample)),
    )
    adapter_np = MockAgentAdapter(task.mock_proposal)
    run_np = tmp_path / "no_plan"
    summary_np = run_campaign(no_plan_cfg, run_np, adapter=adapter_np)
    assert summary_np["completed"] == 6
    assert adapter_np.plan_calls == []
    assert "director=off(fallback)" in (run_np / "campaign.log").read_text()
    assert "### Director Guardrails & Lessons" not in (run_np / "proposals/1/round_brief.md").read_text()


def test_final_test_allow_incomplete_exports_while_locked(tmp_path, prepared):
    import fcntl

    data, sample, private = prepared
    task = load_task("pkdd15_taxi")
    config = build_config(
        task="pkdd15_taxi",
        model="qwen4_35b_a3b",
        director_model="claude_opus_5_5",
        num_agents=1,
        num_evaluators=1,
        max_evaluations=1,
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
