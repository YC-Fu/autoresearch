from copy import deepcopy
from dataclasses import asdict, replace
import json
from pathlib import Path
import subprocess

import numpy as np
import pytest

from autoresearch.agent_adapter import PiAgentAdapter, ProviderQuotaError, _parse_pi_usage
from autoresearch.config import (
    AblationConfig,
    Config,
    ExecutionConfig,
    ModelsConfig,
    SearchConfig,
    build_config,
    load_env,
    load_model_spec,
    load_task_spec,
)
from autoresearch.db import Store
from autoresearch.director import (
    Route,
    _collect_tree_snapshot,
    apply_director_decision,
    build_director_prompt,
    parse_director_json,
    partner_slice_gaps,
    render_round_brief,
    slice_comparison,
)
from autoresearch.evaluator import accepts, build_stage1_pruner
from autoresearch.main import build_parser, config_from_args
from autoresearch.manifest import validate_extension
from autoresearch.metrics import Direction, objective
from autoresearch.task import load_task


def test_env_and_pi_runtime(tmp_path, monkeypatch):
    monkeypatch.delenv("FLASH_LLM_API_KEY", raising=False)
    monkeypatch.setenv("FLASH_LLM_BASE_URL", "https://os.example/v1")
    path = tmp_path / ".env"
    path.write_text('FLASH_LLM_BASE_URL=https://dotenv.example/v1\nFLASH_LLM_API_KEY="local-key"\n')
    load_env(path)
    model = load_model_spec("qwen4_35b_a3b")
    adapter = PiAgentAdapter()
    assert adapter.validate_endpoint(model) is None
    assert adapter.build_runtime_env(model) == {
        "OPENAI_BASE_URL": "https://os.example/v1", "OPENAI_API_KEY": "local-key",
        "PI_MODEL_ID": "ninfer/Qwen4-35B-A3B-NVFP4", "PI_REASONING_EFFORT": "xhigh", "PI_TIMEOUT_S": "1800",
    }
    (tmp_path / "round_brief.md").write_text("Improve the baseline")
    captured = {}

    class FakePopen:
        def __init__(self, cmd, *, cwd, env, stdout, stderr, text, start_new_session):
            captured["cmd"] = cmd
            captured["cwd"] = cwd
            captured["env"] = env
            captured["start_new_session"] = start_new_session
            agent_dir = Path(cmd[cmd.index("--agent-dir") + 1])
            captured["models_json"] = json.loads((agent_dir / "models.json").read_text())
            self.pid = 99999
            self.returncode = 0

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def communicate(self, timeout=None):
            captured["timeout"] = timeout
            return (
                '{"tool": "bash", "cmd": "python check_solution.py"}\n'
                '{"usage": {"input_tokens": 120, "output_tokens": 45, "cost_usd": 0.0012}}\n',
                "",
            )

    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    trace_dir = tmp_path / "trace"
    result = adapter.propose(tmp_path, model, round_id=1, trace_dir=trace_dir)
    assert (result.input_tokens, result.output_tokens, result.cost_usd, result.simulated) == (120, 45, 0.0012, False)
    assert (trace_dir / "agent_trace.jsonl").is_file()
    meta = json.loads((trace_dir / "agent_meta.json").read_text())
    assert meta["model_id"] == "ninfer/Qwen4-35B-A3B-NVFP4"
    assert meta["max_tokens"] == 32768
    assert meta["attempts"] == 1
    assert meta["used_check_solution"] is True
    assert captured["cwd"] == tmp_path
    assert captured["timeout"] == 1800
    assert captured["start_new_session"] is True
    assert captured["env"]["PYTHONDONTWRITEBYTECODE"] == "1"
    assert captured["env"]["OMP_NUM_THREADS"] == "1"
    assert captured["models_json"]["providers"]["custom"]["baseUrl"] == "https://os.example/v1"
    assert "--model" in captured["cmd"] and "custom/ninfer/Qwen4-35B-A3B-NVFP4" in captured["cmd"]

    multi_turn = (
        '{"type":"turn_end","message":{"role":"assistant","usage":{"input":100,"cacheRead":900,"output":50,"cost":{"total":0.01}}}}\n'
        '{"type":"turn_end","message":{"role":"assistant","usage":{"input":200,"cacheRead":800,"output":70,"cost":{"total":0.02}}}}\n'
    )
    assert _parse_pi_usage(multi_turn) == (2000, 120, pytest.approx(0.03))

    monkeypatch.delenv("FLASH_LLM_API_KEY")
    with pytest.raises(ValueError, match="FLASH_LLM_API_KEY"):
        model.resolve_runtime()
    with pytest.raises(ValueError, match="Invalid environment"):
        replace(model, base_url_env="invalid-name")
    with pytest.raises(ValueError, match="max_tokens"):
        replace(model, max_tokens=0)


def test_pi_adapter_retries_exit_and_upstream_stream_errors_and_plans(tmp_path, monkeypatch):
    monkeypatch.setenv("FLASH_LLM_BASE_URL", "https://os.example/v1")
    monkeypatch.setenv("FLASH_LLM_API_KEY", "local-key")
    model = load_model_spec("qwen4_35b_a3b")
    (tmp_path / "round_brief.md").write_text("Improve baseline")
    ws = tmp_path / "workspace"
    ws.mkdir()
    (ws / "solution.py").write_text("# original\n")
    calls = {"count": 0, "saw_original_on_retry": []}

    class FlakyPopen:
        def __init__(self, cmd, *, cwd, env, stdout, stderr, text, start_new_session):
            calls["count"] += 1
            self.pid = 99990 + calls["count"]
            self.attempt = calls["count"]
            if self.attempt == 1:
                (cwd / "workspace" / "solution.py").write_text("# corrupted partial edit\n")
                (cwd / "workspace" / "hypothesis.json").write_text("{broken")
                self.returncode = 1
            elif self.attempt == 2:
                calls["saw_original_on_retry"].append(
                    (cwd / "workspace" / "solution.py").read_text() == "# original\n"
                    and not (cwd / "workspace" / "hypothesis.json").exists()
                )
                (cwd / "workspace" / "solution.py").write_text("# half stream edit\n")
                self.returncode = 0
            else:
                calls["saw_original_on_retry"].append(
                    (cwd / "workspace" / "solution.py").read_text() == "# original\n"
                    and not (cwd / "workspace" / "hypothesis.json").exists()
                )
                self.returncode = 0

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def communicate(self, timeout=None):
            if self.attempt == 1:
                return ("", "502 Bad Gateway")
            if self.attempt == 2:
                return (
                    json.dumps({
                        "type": "turn_end",
                        "message": {
                            "role": "assistant",
                            "stopReason": "error",
                            "errorMessage": "upstream stream closed before any chunk carried finish_reason",
                        },
                    }) + "\n",
                    "",
                )
            return (
                json.dumps({
                    "type": "turn_end",
                    "message": {
                        "role": "assistant",
                        "stopReason": "stop",
                        "content": [{"type": "text", "text": "done"}],
                        "usage": {"input": 50, "cacheRead": 100, "output": 20, "cost": {"total": 0.001}},
                    },
                }) + "\n",
                "",
            )

    monkeypatch.setattr(subprocess, "Popen", FlakyPopen)
    adapter = PiAgentAdapter(max_retries=3, retry_delay_s=0.0)
    trace_dir = tmp_path / "trace"
    result = adapter.propose(tmp_path, model, round_id=7, trace_dir=trace_dir)
    assert calls["count"] == 3
    assert calls["saw_original_on_retry"] == [True, True]
    assert result.input_tokens == 150 and result.output_tokens == 20
    assert json.loads((trace_dir / "agent_meta.json").read_text())["attempts"] == 3

    plan_calls = {"count": 0, "cmd": None}

    class FlakyPlanPopen:
        def __init__(self, cmd, *, cwd, env, stdout, stderr, text, start_new_session):
            plan_calls["count"] += 1
            plan_calls["cmd"] = cmd
            self.pid = 88880 + plan_calls["count"]
            self.attempt = plan_calls["count"]
            self.returncode = 0

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def communicate(self, timeout=None):
            if self.attempt == 1:
                return (
                    json.dumps({
                        "type": "turn_end",
                        "message": {
                            "role": "assistant",
                            "stopReason": "error",
                            "errorMessage": "upstream stream closed before any chunk carried finish_reason",
                        },
                    }) + "\n",
                    "",
                )
            body = json.dumps({
                "portfolio_assessment": "Healthy diversity.",
                "global_lessons": ["Avoid duplicate tree stacks"],
                "work_orders": [{
                    "action": "branch", "branch": "ordinal-gbdt", "parent_id": 1, "partner_id": None,
                    "goal": "Build ordinal GBDT branch", "runtime_budget_s": 120,
                }],
            })
            return (
                json.dumps({
                    "type": "turn_end",
                    "message": {
                        "role": "assistant",
                        "stopReason": "stop",
                        "content": [{"type": "thinking", "thinking": "analyze"}, {"type": "text", "text": body}],
                        "usage": {"input": 300, "output": 80, "cost": {"total": 0.005}},
                    },
                }) + "\n",
                "",
            )

    monkeypatch.setattr(subprocess, "Popen", FlakyPlanPopen)
    plan_trace = tmp_path / "plan_trace"
    plan_res = adapter.plan("Plan context", model, system_prompt="Be concise", trace_dir=plan_trace)
    assert plan_calls["count"] == 2
    assert "--no-tools" in plan_calls["cmd"] and "--system-prompt" in plan_calls["cmd"]
    assert (plan_res.input_tokens, plan_res.output_tokens, plan_res.cost_usd) == (300, 80, 0.005)
    parsed = parse_director_json(plan_res.text)
    assert parsed["work_orders"][0]["branch"] == "ordinal-gbdt"
    assert (plan_trace / "plan_meta.json").is_file()


def test_pi_adapter_aborts_immediately_on_quota_or_auth_errors(tmp_path, monkeypatch):
    monkeypatch.setenv("FLASH_LLM_BASE_URL", "https://os.example/v1")
    monkeypatch.setenv("FLASH_LLM_API_KEY", "local-key")
    model = load_model_spec("qwen4_35b_a3b")
    (tmp_path / "round_brief.md").write_text("Improve baseline")
    ws = tmp_path / "workspace"
    ws.mkdir()
    (ws / "solution.py").write_text("# original\n")
    calls = {"count": 0}

    class QuotaPopen:
        def __init__(self, cmd, *, cwd, env, stdout, stderr, text, start_new_session):
            calls["count"] += 1
            self.pid = 77770 + calls["count"]
            self.returncode = 0

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def communicate(self, timeout=None):
            return (
                json.dumps({
                    "type": "turn_end",
                    "message": {
                        "role": "assistant",
                        "stopReason": "error",
                        "errorMessage": "429 insufficient_quota: monthly quota exceeded",
                    },
                }) + "\n",
                "",
            )

    monkeypatch.setattr(subprocess, "Popen", QuotaPopen)
    adapter = PiAgentAdapter(max_retries=4, retry_delay_s=0.0)
    with pytest.raises(ProviderQuotaError, match="insufficient_quota"):
        adapter.propose(tmp_path, model, round_id=1)
    assert calls["count"] == 1

    calls["count"] = 0
    with pytest.raises(ProviderQuotaError, match="insufficient_quota"):
        adapter.plan("Plan", model, system_prompt="sys")
    assert calls["count"] == 1


def test_config_models_tasks_and_cli_aliases(tmp_path):
    with pytest.raises(ValueError, match="fold_std_weight"):
        SearchConfig(fold_std_weight=float("nan"))
    with pytest.raises(ValueError, match="num_agents"):
        SearchConfig(num_agents=True)
    with pytest.raises(ValueError, match="ensemble_min_gain"):
        SearchConfig(ensemble_min_gain=-0.1)
    assert SearchConfig(num_agents=4, num_evaluators=2).max_pending_jobs == 4
    assert SearchConfig(num_agents=2, num_evaluators=2).max_pending_jobs == 2
    assert ExecutionConfig(timeout_s=60).smoke_timeout_s == 30
    assert ExecutionConfig(timeout_s=300).smoke_timeout_s == 75
    assert ExecutionConfig(timeout_s=1200).smoke_timeout_s == 120
    with pytest.raises(ValueError, match="enable_memory"):
        AblationConfig(enable_memory="false")

    taxi = load_task_spec("pkdd15_taxi")
    assert taxi.task == "pkdd15_taxi" and taxi.timeout_s == 1200 and taxi.soft_runtime_s == 240
    assert taxi.fold_std_weight == 0.10 and taxi.overfit_weight == 0.05 and taxi.overfit_margin == 0.025
    pru = load_task_spec("prudential_life")
    assert pru.task == "prudential_life" and pru.timeout_s == 300 and pru.soft_runtime_s == 120
    assert pru.fold_std_weight == 0.15 and pru.overfit_weight == 0.08 and pru.overfit_margin == 0.03
    with pytest.raises(FileNotFoundError, match="Unknown model profile"):
        load_model_spec("nonexistent_model")

    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["--task", "prudential_life", "--exp-id", "incomplete"])

    # Single-model Pro-only CLI with --model and --effort.
    cfg_main = config_from_args(
        parser.parse_args([
            "--task", "pkdd15_taxi", "--exp-id", "taxi-pro",
            "--model", "gpt62_sol_high", "--effort", "medium",
            "--agents", "2", "--evaluators", "2",
        ]),
        env_path=tmp_path / ".env",
    )
    assert cfg_main.models.director is None and cfg_main.director_tier == "main"
    assert cfg_main.models.main.model_id == "codex/gpt-6.2-sol"
    assert cfg_main.models.main.reasoning_effort == "medium"
    assert cfg_main.search.max_evaluations == 30

    # Legacy aliases (--flash-model, --pro-model, --flash-effort, --pro-effort) still work cleanly.
    cfg_split = config_from_args(
        parser.parse_args([
            "--task", "prudential_life", "--exp-id", "pru-split",
            "--flash-model", "qwen4_35b_a3b", "--flash-effort", "high",
            "--pro-model", "deepseek_v4_flash", "--pro-effort", "medium",
            "--agents", "2", "--evaluators", "2", "--max-evaluations", "20",
        ]),
        env_path=tmp_path / ".env",
    )
    assert cfg_split.uses_director_model is True and cfg_split.director_tier == "director"
    assert cfg_split.director_model.model_id == "auto/deepseek-v4.1-flash"
    assert cfg_split.director_model.reasoning_effort == "medium"
    assert cfg_split.coder_model.reasoning_effort == "high"
    assert cfg_split.search.max_evaluations == 20

    # Invalid combinations fail fast.
    with pytest.raises(ValueError, match="no active role"):
        config_from_args(
            parser.parse_args([
                "--task", "prudential_life", "--exp-id", "bad",
                "--model", "qwen4_35b_a3b", "--director-model", "deepseek_v4_flash",
                "--agents", "1", "--evaluators", "1", "--no-planning",
            ]),
            env_path=tmp_path / ".env",
        )
    with pytest.raises(ValueError, match="--director-effort"):
        config_from_args(
            parser.parse_args([
                "--task", "prudential_life", "--exp-id", "bad2",
                "--model", "qwen4_35b_a3b", "--director-effort", "high",
                "--agents", "1", "--evaluators", "1",
            ]),
            env_path=tmp_path / ".env",
        )


def test_campaign_extension_only_changes_budget_and_workers(tmp_path):
    cfg = build_config(
        task="pkdd15_taxi",
        model="gpt62_sol_high",
        num_agents=2,
        num_evaluators=2,
        max_evaluations=10,
        env_path=tmp_path / ".env",
    )
    old = json.loads(json.dumps(asdict(cfg)))
    new = deepcopy(old)
    new["search"].update(max_evaluations=30, num_agents=3, num_evaluators=2)
    validate_extension(old, new)
    for key, value in (("overfit_margin", 0.01), ("fold_std_weight", 0.25)):
        invalid = deepcopy(new)
        invalid["search"][key] = value
        with pytest.raises(ValueError, match="Only max_evaluations, num_agents and num_evaluators"):
            validate_extension(old, invalid)
    invalid = deepcopy(new)
    invalid["search"]["max_evaluations"] = 4
    with pytest.raises(ValueError, match="cannot reduce max_evaluations"):
        validate_extension(old, invalid)


@pytest.mark.parametrize(("direction", "primary", "expected"), [("minimize", 0.40, 0.425), ("maximize", 0.65, 0.625)])
def test_objective_uses_primary_metric_and_per_task_penalties(direction, primary, expected):
    search = SearchConfig(fold_std_weight=0.10, overfit_weight=0.05, overfit_margin=0.025)
    parent = {"objective": 0.50}
    candidate = {"primary_metric": primary, "mean_metric": primary + 0.1, "fold_std": 0.25}
    assert objective(candidate, search, direction) == pytest.approx(expected)
    assert accepts(candidate, parent, search, direction)
    # Overfit gap below margin incurs zero penalty; above margin incurs overfit_weight * excess.
    assert objective({**candidate, "overfit_gap": 0.02}, search, direction) == pytest.approx(expected)
    overfit_obj = objective({**candidate, "overfit_gap": 0.125}, search, direction)
    assert overfit_obj == pytest.approx(expected + Direction(direction).sign * 0.005)
    with pytest.raises(ValueError, match="Direction"):
        objective(candidate, search, "ascending")


def test_dynamic_stage1_pruner_respects_branch_and_iterate():
    search = SearchConfig(stage1_margin=0.15)
    parent = {"fold_metrics": [0.42]}
    # iterate anchors against better of parent_fold0 and baseline_fold0 (0.42 + 0.15 = 0.57).
    p_iter = build_stage1_pruner({"action": "iterate"}, parent, 0.60, search, Direction.MINIMIZE)
    assert p_iter(0.59) is True and p_iter(0.50) is False
    # branch anchors against baseline_fold0 (0.60 + 0.15 = 0.75).
    p_branch = build_stage1_pruner({"action": "branch"}, parent, 0.60, search, Direction.MINIMIZE)
    assert p_branch(0.65) is False and p_branch(0.76) is True
    # Maximize direction.
    p_max = build_stage1_pruner({"action": "iterate"}, {"fold_metrics": [0.85]}, 0.70, search, Direction.MAXIMIZE)
    assert p_max(0.68) is True and p_max(0.75) is False


def test_tree_director_validation_synthesize_and_topup(tmp_path):
    store = Store(tmp_path / "state.db")
    store.initialize(task="pkdd15_taxi", metric_name="RMSLE", direction="minimize")
    store.register_baseline({"primary_metric": 0.60, "mean_metric": 0.60, "fold_std": 0.0}, 0.60)
    (tmp_path / "baseline").mkdir()
    (tmp_path / "baseline/solution.py").write_text("# base\n")

    with store.connection(write=True) as conn:
        for idx, (branch, metric) in enumerate([("lgbm-core", 0.41), ("xgb-core", 0.43), ("ordinal", 0.45)], start=1):
            (tmp_path / f"p{idx}.py").write_text(f"# {branch}\n")
            np.save(tmp_path / f"oof{idx}.npy", np.full(10, 100.0 + idx))
            jid = conn.execute(
                "INSERT INTO jobs(state, branch, action, status, accepted, finished_order) VALUES ('done', ?, 'branch', 'evaluated', 1, ?) RETURNING id",
                (branch, idx),
            ).fetchone()[0]
            conn.execute(
                """INSERT INTO programs(job_id, parent_id, branch, solution_path, oof_path,
                   primary_metric, mean_metric, fold_std, objective, accepted)
                   VALUES (?, 1, ?, ?, ?, ?, ?, 0.01, ?, 1)""",
                (jid, branch, f"p{idx}.py", f"oof{idx}.npy", metric, metric, metric),
            )

    cfg = Config(
        task="pkdd15_taxi",
        models=ModelsConfig(main=load_model_spec("gpt62_sol_high"), director=None),
        search=SearchConfig(max_evaluations=20, num_agents=2, num_evaluators=2),
        ablation=AblationConfig(),
        execution=ExecutionConfig(),
    )
    task = load_task("pkdd15_taxi")
    snapshot = _collect_tree_snapshot(store, cfg, task, data=None)
    # Invalid partner_id=999 on synthesize downgrades to iterate; invalid parent_id=999 falls back to winner P2;
    # branch name is sanitized; missing second order is topped up deterministically.
    parsed = {
        "portfolio_assessment": "Test validation",
        "global_lessons": ["Lesson 1"],
        "work_orders": [
            {"action": "synthesize", "branch": "XGB Core!", "parent_id": 999, "partner_id": 999,
             "goal": "Synthesize features", "runtime_budget_s": 200},
        ],
    }
    applied = apply_director_decision(store, cfg, task, snapshot, parsed, batch_size=2, plan_id=None)
    assert len(applied) == 2
    assert applied[0]["branch"] == "xgb-core"
    assert applied[0]["action"] == "iterate" and applied[0]["partner_id"] is None
    assert applied[0]["parent_id"] == 2  # global winner
    assert applied[1]["branch"] == "lgbm-core"


def test_brief_3_sections_synthesize_no_conflict_and_ablation_leaks():
    route_synth = Route(branch="xgb-core", parent_id=6, partner_id=22, tier="main", action="synthesize")
    parent = {"id": 6, "branch": "xgb-core", "primary_metric": 0.431, "objective": 0.435, "fold_std": 0.02}
    brief = render_round_brief(
        route=route_synth,
        metric_name="RMSLE",
        direction=Direction.MINIMIZE,
        goal="Graft partner's distance-ratio features into xgb-core.",
        runtime_budget_s=240,
        timeout_s=1200,
        overfit_margin=0.025,
        parent=parent,
        parent_diag={"feedback_sentinel": 0.25},
        partner_source="# PARTNER_SENTINEL_CODE\n",
        partner_gaps=[{"slice": "prefix_length/>30", "count": 200, "share": 0.4, "partner_advantage": 0.05}],
        ensemble_weak=[],
        recent_history=[{"axis": "hist_axis", "hypothesis": "hist_hyp", "rationale": "r", "status": "evaluated", "accepted": True}],
        global_confirmed=[{"branch": "lgbm-core", "axis": "win_axis", "hypothesis": "win_hyp"}],
        peer_summaries=[{"branch": "lgbm-core", "program_id": 22, "axis": "peer_axis", "hypothesis": "peer_hyp"}],
        global_lessons=["global lesson sentinel"],
        ablation=AblationConfig(),
        has_check_script=True,
    )
    assert "## Mission" in brief and "## Context & Evidence" in brief and "## Contract" in brief
    assert "PARTNER_SENTINEL_CODE" in brief and "prefix_length/>30" in brief
    assert "### Director Guardrails & Lessons" not in brief
    assert "global lesson sentinel" not in brief
    assert "check_solution.py" in brief

    # Ablation checks on an iterate brief.
    route_iter = Route(branch="lgbm-core", parent_id=6, partner_id=None, tier="main", action="iterate")
    common = dict(
        route=route_iter, metric_name="RMSLE", direction=Direction.MINIMIZE, goal="Improve speed features.",
        runtime_budget_s=240, timeout_s=1200, overfit_margin=0.025, parent=parent,
        parent_diag={"feedback_sentinel": 0.25}, partner_source=None, partner_gaps=[], ensemble_weak=[],
        recent_history=[{"axis": "hist_axis", "hypothesis": "hist_hyp", "rationale": "r", "status": "evaluated", "accepted": True}],
        global_confirmed=[{"branch": "lgbm-core", "axis": "win_axis", "hypothesis": "win_hyp"}],
        peer_summaries=[{"branch": "xgb-core", "program_id": 7, "axis": "peer_axis", "hypothesis": "peer_hyp"}],
        global_lessons=["global lesson sentinel"], has_check_script=True,
    )
    no_mem = render_round_brief(**common, ablation=AblationConfig(enable_memory=False))
    assert "hist_hyp" not in no_mem and "peer_hyp" not in no_mem and "feedback_sentinel" in no_mem
    no_fb = render_round_brief(**common, ablation=AblationConfig(enable_feedback=False))
    assert "feedback_sentinel" not in no_fb and "0.431" not in no_fb and "hist_hyp" in no_fb
    no_plan = render_round_brief(**common, ablation=AblationConfig(enable_planning=False))
    assert "global lesson sentinel" not in no_plan


def test_director_prompt_full_code_ensemble_and_tiny_slice_filter(tmp_path):
    store = Store(tmp_path / "state.db")
    task = load_task("pkdd15_taxi")
    store.initialize(**task.metadata())
    store.register_baseline({"primary_metric": 0.60, "mean_metric": 0.60, "fold_std": 0.0}, 0.60)
    (tmp_path / "baseline").mkdir()
    (tmp_path / "baseline/solution.py").write_text("# base\n")

    # Write a 9,000-char leader file and verify FULL code (including middle sentinel) appears in Director prompt!
    big_code = "# HEADER\n" + ("x = 1\n" * 600) + "# MIDDLE_SENTINEL_INTACT\n" + ("y = 2\n" * 600) + "# FOOTER\n"
    (tmp_path / "p0.py").write_text(big_code)
    (tmp_path / "p1.py").write_text("# BRANCH_1_CODE\n")
    (tmp_path / "diag0.json").write_text(json.dumps({
        "overfit_gap": 0.015,
        "slices": {
            "prefix_length": {
                "1": {"count": 10, "rmsle": 0.90},       # tiny tail: 10/1010 = 0.99% share -> filtered out!
                "2-10": {"count": 1000, "rmsle": 0.42},  # substantial: 99% share -> kept!
            }
        },
    }))
    (tmp_path / "diag1.json").write_text(json.dumps({
        "overfit_gap": 0.010,
        "slices": {
            "prefix_length": {
                "1": {"count": 10, "rmsle": 0.40},
                "2-10": {"count": 1000, "rmsle": 0.45},
            }
        },
    }))
    with store.connection(write=True) as conn:
        for idx, (branch, sol, diag, m) in enumerate([
            ("lgbm-core", "p0.py", "diag0.json", 0.42),
            ("xgb-core", "p1.py", "diag1.json", 0.44),
        ], start=1):
            jid = conn.execute(
                "INSERT INTO jobs(state, branch, action, status, accepted, result, finished_order) VALUES ('done', ?, 'branch', 'evaluated', 1, ?, ?) RETURNING id",
                (branch, json.dumps({"status": "evaluated", "duration_s": 120.0, "overfit_gap": 0.015}), idx),
            ).fetchone()[0]
            conn.execute(
                """INSERT INTO programs(job_id, parent_id, branch, solution_path, diagnostics_path,
                   primary_metric, mean_metric, fold_std, objective, accepted)
                   VALUES (?, 1, ?, ?, ?, ?, ?, 0.01, ?, 1)""",
                (jid, branch, sol, diag, m, m, m),
            )

    cfg = Config(
        task="pkdd15_taxi",
        models=ModelsConfig(main=load_model_spec("gpt62_sol_high"), director=None),
        search=SearchConfig(max_evaluations=20, num_agents=2, num_evaluators=2),
        ablation=AblationConfig(),
        execution=ExecutionConfig(),
    )
    snapshot = _collect_tree_snapshot(store, cfg, task, data=None)
    assert len(snapshot["slices"]) == 1
    assert snapshot["slices"][0]["slice"] == "prefix_length/2-10"  # Tiny 10-row tail filtered out!
    prompt = build_director_prompt(store, cfg, task, snapshot, batch_size=2)
    assert "MIDDLE_SENTINEL_INTACT" in prompt
    assert "## Full Experiment Tree" in prompt
    assert "## Cross-Branch Slice Comparison" in prompt

    # Verify partner_slice_gaps also filters out tiny tails.
    gaps = partner_slice_gaps(
        json.loads((tmp_path / "diag1.json").read_text()),
        json.loads((tmp_path / "diag0.json").read_text()),
        Direction.MINIMIZE,
    )
    assert len(gaps) == 1 and gaps[0]["slice"] == "prefix_length/2-10"
