from copy import deepcopy
from dataclasses import asdict, replace
import json
from pathlib import Path
import subprocess

import pytest

from autoresearch.agent_adapter import PiAgentAdapter, _parse_pi_usage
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
from autoresearch.evaluator import build_stage1_pruner
from autoresearch.main import build_parser, config_from_args
from autoresearch.manifest import validate_extension
from autoresearch.metrics import Direction
from autoresearch.planner import _slice_comparison, build_plan_prompt, parse_plan_json, replan_trigger
from autoresearch.router import (
    Route,
    _partner_slice_gaps,
    _select_parent,
    accepts,
    choose_route,
    model_route,
    objective,
    render_brief,
)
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
    assert captured["env"]["OPENBLAS_NUM_THREADS"] == "1"
    assert captured["env"]["MKL_NUM_THREADS"] == "1"
    assert captured["models_json"]["providers"]["custom"]["baseUrl"] == "https://os.example/v1"
    assert captured["models_json"]["providers"]["custom"]["apiKey"] == "local-key"
    assert captured["models_json"]["providers"]["custom"]["models"] == [
        {"id": "ninfer/Qwen4-35B-A3B-NVFP4", "maxTokens": 32768}
    ]
    assert "--model" in captured["cmd"] and "custom/ninfer/Qwen4-35B-A3B-NVFP4" in captured["cmd"]
    pro = load_model_spec("claude_opus_5_5")
    assert pro.model_id == "auto/claude-opus-5-5"
    assert pro.reasoning_effort == "medium"
    assert pro.max_tokens == 32768

    # Real pi multi-turn usage accumulates input + cacheRead, output, and cost.total across turn_end events.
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
                # Simulates real pi behavior: exits 0 while emitting stopReason="error" on stream drop!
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
                            "content": [{"type": "thinking", "thinking": "..."}],
                            "usage": {"input": 0, "output": 0, "cost": {"total": 0}},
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
    meta = json.loads((trace_dir / "agent_meta.json").read_text())
    assert meta["attempts"] == 3

    # Verify plan() invokes pi with --no-tools, retries stream drop, and extracts assistant JSON text.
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
                "global_lessons": ["Avoid duplicate tree stacks"],
                "island_plans": [{"island": 0, "paradigm": "Ordinal GBDT", "diagnosis": "d", "next_hypotheses": ["h1"]}],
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
    parsed = parse_plan_json(plan_res.text, islands=1)
    assert parsed["island_plans"][0]["paradigm"] == "Ordinal GBDT"
    assert (plan_trace / "plan_meta.json").is_file()


def test_config_models_tasks_and_orthogonal_cli(tmp_path):
    with pytest.raises(ValueError, match="acceptance_alpha"):
        SearchConfig(acceptance_alpha=float("nan"))
    with pytest.raises(ValueError, match="num_agents"):
        SearchConfig(num_agents=True)
    with pytest.raises(ValueError, match="pro_coding"):
        SearchConfig(pro_coding="yes")
    with pytest.raises(ValueError, match="complementarity_gain"):
        SearchConfig(complementarity_gain=-0.1)
    with pytest.raises(ValueError, match="sampling_temperature"):
        SearchConfig(sampling_temperature=0.0)
    with pytest.raises(ValueError, match="island_top_k"):
        SearchConfig(island_top_k=0)
    assert SearchConfig().stagnation_threshold == 4
    assert SearchConfig().crossover_cooldown == 2
    assert SearchConfig(islands=1, num_agents=4, num_evaluators=2).max_pending_jobs == 1
    assert SearchConfig(islands=4, num_agents=4, num_evaluators=2).max_pending_jobs == 5
    assert SearchConfig(max_evaluations=50).replan_cooldown == 10
    assert SearchConfig(max_evaluations=100).replan_cooldown == 20
    assert SearchConfig(max_evaluations=10).replan_cooldown == 8
    assert SearchConfig(islands=3, max_evaluations=30).milestone_replan_every == 9
    assert SearchConfig(islands=4, max_evaluations=30).milestone_replan_every == 12
    assert SearchConfig(islands=2, max_evaluations=50).milestone_replan_every == 10
    assert ExecutionConfig(timeout_s=60).smoke_timeout_s == 30
    assert ExecutionConfig(timeout_s=300).smoke_timeout_s == 75
    assert ExecutionConfig(timeout_s=1200).smoke_timeout_s == 120
    with pytest.raises(ValueError, match="enable_memory"):
        AblationConfig(enable_memory="false")

    taxi = load_task_spec("pkdd15_taxi")
    assert taxi.task == "pkdd15_taxi" and taxi.timeout_s == 1200
    pru = load_task_spec("prudential_life")
    assert pru.task == "prudential_life" and pru.timeout_s == 300 and pru.stage1_margin == 0.08
    ds = load_model_spec("deepseek_v4_flash")
    assert ds.model_id == "auto/deepseek-v4.1-flash" and ds.reasoning_effort == "high"
    with pytest.raises(FileNotFoundError, match="Unknown model profile"):
        load_model_spec("nonexistent_model")

    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["--task", "prudential_life", "--exp-id", "incomplete"])

    # 1. Pro plans/advises, Flash handles all coding (default --pro-coding off).
    args_adv = parser.parse_args([
        "--task", "prudential_life", "--exp-id", "pru-adv",
        "--pro-model", "deepseek_v4_flash", "--flash-model", "qwen4_35b_a3b",
        "--pro-effort", "medium", "--flash-effort", "high",
        "--islands", "4", "--agents", "4", "--evaluators", "2", "--max-evaluations", "50",
        "--reset-every", "25", "--timeout-s", "180",
    ])
    cfg_adv = config_from_args(args_adv, env_path=tmp_path / ".env")
    assert cfg_adv.uses_pro_model is True
    assert cfg_adv.planner_tier == "pro" and cfg_adv.planner_model.model_id == "auto/deepseek-v4.1-flash"
    assert cfg_adv.models.pro.reasoning_effort == "medium"
    assert cfg_adv.models.flash.reasoning_effort == "high"
    assert cfg_adv.search.pro_coding is False
    assert cfg_adv.execution.timeout_s == 180 and cfg_adv.execution.smoke_timeout_s == 45

    # 2. Flash only (handles both planning and coding), and Flash only + --no-planning.
    base_flash = [
        "--task", "prudential_life", "--exp-id", "pru-f",
        "--flash-model", "qwen4_35b_a3b",
        "--islands", "4", "--agents", "4", "--evaluators", "2", "--max-evaluations", "50",
    ]
    cfg_f = config_from_args(parser.parse_args(base_flash), env_path=tmp_path / ".env")
    assert cfg_f.models.pro is None and cfg_f.uses_pro_model is False and cfg_f.planner_tier == "flash"
    cfg_f_noplan = config_from_args(parser.parse_args([*base_flash, "--no-planning"]), env_path=tmp_path / ".env")
    assert cfg_f_noplan.ablation.enable_planning is False and cfg_f_noplan.uses_pro_model is False

    # 2b. Pro-only single-model mode via --model alias and default 20 evaluations with planning enabled.
    cfg_pro_only = config_from_args(
        parser.parse_args([
            "--task", "prudential_life", "--exp-id", "pru-pro-only",
            "--model", "gpt62_sol_high",
            "--islands", "4", "--agents", "4", "--evaluators", "2",
        ]),
        env_path=tmp_path / ".env",
    )
    assert cfg_pro_only.models.pro is None
    assert cfg_pro_only.models.flash.model_id == "codex/gpt-6.2-sol"
    assert cfg_pro_only.planner_model.model_id == "codex/gpt-6.2-sol"
    assert cfg_pro_only.ablation.enable_planning is True
    assert cfg_pro_only.search.max_evaluations == 20
    assert cfg_pro_only.search.max_island_lead == 2

    # 3. AlphaEvolve contrast: --pro-coding + --no-planning (Pro does structural coding only).
    cfg_ae = config_from_args(
        parser.parse_args([*base_flash, "--pro-model", "deepseek_v4_flash", "--pro-coding", "--no-planning"]),
        env_path=tmp_path / ".env",
    )
    assert cfg_ae.uses_pro_model is True and cfg_ae.search.pro_coding is True and cfg_ae.ablation.enable_planning is False

    # 4. Invalid combinations fail fast.
    with pytest.raises(ValueError, match="--pro-coding requires --pro-model"):
        config_from_args(parser.parse_args([*base_flash, "--pro-coding"]), env_path=tmp_path / ".env")

    with pytest.raises(ValueError, match="--pro-model has no active role"):
        config_from_args(
            parser.parse_args([*base_flash, "--pro-model", "deepseek_v4_flash", "--no-planning"]),
            env_path=tmp_path / ".env",
        )

    with pytest.raises(ValueError, match="--pro-effort requires --pro-model"):
        config_from_args(parser.parse_args([*base_flash, "--pro-effort", "high"]), env_path=tmp_path / ".env")


def test_campaign_extension_only_changes_budget_and_workers(tmp_path):
    cfg = build_config(
        task="pkdd15_taxi",
        flash_model="qwen4_35b_a3b",
        pro_model="claude_opus_5_5",
        pro_coding=True,
        islands=3,
        num_agents=1,
        num_evaluators=1,
        max_evaluations=8,
        env_path=tmp_path / ".env",
    )
    old = json.loads(json.dumps(asdict(cfg)))
    new = deepcopy(old)
    new["search"].update(max_evaluations=50, num_agents=3, num_evaluators=2)
    validate_extension(old, new)
    for key, value in (("islands", 2), ("stagnation_threshold", 5), ("pro_coding", False)):
        invalid = deepcopy(new)
        invalid["search"][key] = value
        with pytest.raises(ValueError, match="Only max_evaluations, num_agents and num_evaluators"):
            validate_extension(old, invalid)
    invalid = deepcopy(new)
    invalid["search"]["max_evaluations"] = 4
    with pytest.raises(ValueError, match="cannot reduce max_evaluations"):
        validate_extension(old, invalid)
    invalid = deepcopy(new)
    invalid["execution"]["timeout_s"] = 300
    with pytest.raises(ValueError, match="Campaign config field 'execution' changed"):
        validate_extension(old, invalid)


@pytest.mark.parametrize(("status", "stagnation", "partner", "expected"), [
    (None, 0, None, ("pro", "cold_start")),
    (None, 1, None, ("pro", "cold_start")),
    # Repeated cold-start failures fall back to flash instead of burning Pro in a loop.
    (None, 2, None, ("flash", "cold_start")),
    ("reset", 0, None, ("pro", "reset")),
    ("stage1_pruned", 1, None, ("flash", "routine")),
    ("evaluated", 0, 5, ("pro", "crossover")),
    ("evaluated", 1, None, ("flash", "routine")),
    ("evaluated", 3, None, ("flash", "routine")),
    ("evaluated", 4, None, ("pro", "stagnation")),
    ("evaluated", 4, 5, ("pro", "stagnation")),
    ("evaluated", 5, None, ("flash", "routine")),
    ("evaluated", 7, None, ("flash", "routine")),
    ("evaluated", 8, None, ("pro", "stagnation")),
])
def test_model_routes_pro_coding_rules(status, stagnation, partner, expected):
    island = {"last_status": status, "stagnation": stagnation}
    pro_on = SearchConfig(islands=4, max_evaluations=50, pro_coding=True, stagnation_threshold=4)
    assert model_route(island, partner, pro_on) == expected

    # With pro_coding=False, tier stays flash while preserving exact reason.
    pro_off = replace(pro_on, pro_coding=False)
    assert model_route(island, partner, pro_off) == ("flash", expected[1])


def test_parse_plan_json_and_replan_triggers(tmp_path):
    fenced = 'Sure, here is the plan:\n```json\n{"global_lessons": ["Keep features compact"], "island_plans": [{"island": "0", "paradigm": "GBDT", "diagnosis": "baseline", "next_hypotheses": ["Add BMI*Age"]}, {"island": 99, "paradigm": "ignored", "next_hypotheses": ["x"]}]}\n```'
    parsed = parse_plan_json(fenced, islands=2)
    assert parsed["global_lessons"] == ["Keep features compact"]
    assert len(parsed["island_plans"]) == 1 and parsed["island_plans"][0]["island"] == 0

    with pytest.raises(ValueError, match="valid JSON object"):
        parse_plan_json("no json here", islands=2)

    store = Store(tmp_path / "state.db")
    store.initialize(task="pkdd15_taxi", metric_name="RMSLE", direction="minimize")
    store.register_baseline({"primary_metric": 0.60, "mean_metric": 0.60, "fold_std": 0.0}, 0.60, 2)
    cfg = Config(
        task="pkdd15_taxi",
        models=ModelsConfig(flash=load_model_spec("qwen4_35b_a3b"), pro=load_model_spec("deepseek_v4_flash")),
        search=SearchConfig(islands=2, max_evaluations=30, stagnation_threshold=4),
        ablation=AblationConfig(),
        execution=ExecutionConfig(),
    )
    store.record_plan(
        trigger="initial", at_completed=0, tier="pro", model_id="m", status="ok",
        plan=parsed, error=None, input_tokens=10, output_tokens=10, cost_usd=0.0, simulated=True,
    )
    # Cooldown is max(8, 30//5) = 8; with 0 completed, trigger is None.
    assert replan_trigger(store, cfg, Direction.MINIMIZE) is None

    # Insert 8 done jobs without beating baseline -> hits cooldown and global_stagnation (>= 4) + stagnation.
    with store.connection(write=True) as conn:
        for idx in range(1, 9):
            conn.execute(
                "INSERT INTO jobs(state, island, status, accepted, finished_order) VALUES ('done', 0, 'evaluated', 0, ?)",
                (idx,),
            )
        conn.execute("UPDATE islands SET stagnation=4 WHERE id=0")
    assert replan_trigger(store, cfg, Direction.MINIMIZE) == "stagnation"

    # Reset since last plan takes priority.
    with store.connection(write=True) as conn:
        conn.execute("INSERT INTO events(job_id, kind, payload) VALUES (8, 'island_reset', '{}')")
    assert replan_trigger(store, cfg, Direction.MINIMIZE) == "reset"

    # Tail guard (remaining < 4) blocks replanning near end of budget.
    near_end = replace(cfg, search=replace(cfg.search, max_evaluations=11))
    assert replan_trigger(store, near_end, Direction.MINIMIZE) is None

    # Disabling planning disables replanning.
    no_plan = replace(cfg, models=ModelsConfig(flash=cfg.models.flash, pro=None),
                      ablation=AblationConfig(enable_planning=False))
    assert replan_trigger(store, no_plan, Direction.MINIMIZE) is None

    # Milestone replanning wakes the planner periodically even during winning streaks (0 stagnation, no reset).
    store_m = Store(tmp_path / "milestone.db")
    store_m.initialize(task="pkdd15_taxi", metric_name="RMSLE", direction="minimize")
    store_m.register_baseline({"primary_metric": 0.60, "mean_metric": 0.60, "fold_std": 0.0}, 0.60, 3)
    store_m.record_plan(
        trigger="initial", at_completed=0, tier="flash", model_id="m", status="ok",
        plan=parsed, error=None, input_tokens=10, output_tokens=10, cost_usd=0.0, simulated=True,
    )
    cfg_m = Config(
        task="pkdd15_taxi",
        models=ModelsConfig(flash=load_model_spec("gpt62_sol_high"), pro=None),
        search=SearchConfig(islands=3, max_evaluations=30, stagnation_threshold=4),
        ablation=AblationConfig(),
        execution=ExecutionConfig(),
    )
    with store_m.connection(write=True) as conn:
        for idx in range(1, 9):
            jid = conn.execute(
                "INSERT INTO jobs(state, island, status, accepted, finished_order) VALUES ('done', ?, 'evaluated', 1, ?) RETURNING id",
                (idx % 3, idx),
            ).fetchone()[0]
            metric = 0.55 - 0.01 * idx
            conn.execute(
                """INSERT INTO programs(job_id, island, generation, solution_path, primary_metric,
                   mean_metric, fold_std, objective, accepted, active)
                   VALUES (?, ?, 0, 's.py', ?, ?, 0.0, ?, 1, 1)""",
                (jid, idx % 3, metric, metric, metric),
            )
    # At completed=8, cooldown (8) is met, but milestone_replan_every=9 is not yet reached and stagnation=0.
    assert replan_trigger(store_m, cfg_m, Direction.MINIMIZE) is None
    with store_m.connection(write=True) as conn:
        jid = conn.execute(
            "INSERT INTO jobs(state, island, status, accepted, finished_order) VALUES ('done', 0, 'evaluated', 1, 9) RETURNING id"
        ).fetchone()[0]
        conn.execute(
            """INSERT INTO programs(job_id, island, generation, solution_path, primary_metric,
               mean_metric, fold_std, objective, accepted, active)
               VALUES (?, 0, 0, 's.py', 0.45, 0.45, 0.0, 0.45, 1, 1)""",
            (jid,),
        )
    assert replan_trigger(store_m, cfg_m, Direction.MINIMIZE) == "milestone"
    # Tail guard still suppresses milestone replans when remaining < 4.
    near_end_m = replace(cfg_m, search=replace(cfg_m.search, max_evaluations=12))
    assert replan_trigger(store_m, near_end_m, Direction.MINIMIZE) is None


def test_ablation_removes_blocks_without_leaks():
    route = Route(0, 0, 1, 2, "pro", "stagnation")
    inputs = dict(
        metric_name="RMSLE",
        memory={"island_recent": [{"hypothesis": "memory sentinel", "rationale": "rat sentinel"}], "global_confirmed": []},
        diagnostics={"feedback sentinel": 0.25},
        partner_source="partner sentinel",
        island_archive=[
            {"program_id": 1, "primary_metric": 0.52, "fold_std": 0.01, "axis": "arc_axis_1", "hypothesis": "arc_hyp_1"},
            {"program_id": 2, "primary_metric": 0.55, "fold_std": 0.02, "axis": "arc_axis_2", "hypothesis": "arc_hyp_2"},
        ],
        other_islands=[{"island": 1, "primary_metric": 0.51, "axis": "sib_axis", "hypothesis": "sib_hyp"}],
        partner_blend=(0.6, 0.015),
        partner_slice_gaps=[{
            "slice": "prefix_length/>30", "metric": "rmsle",
            "parent": 0.30, "partner": 0.25, "partner_advantage": 0.05,
        }],
        has_check_script=True,
        advisor_plan={
            "plan_id": 1,
            "trigger": "initial",
            "global_lessons": ["advisor lesson sentinel"],
            "island_plan": {"island": 0, "paradigm": "Ordinal GBDT", "diagnosis": "d", "next_hypotheses": ["h1"]},
        },
    )
    parent = {"primary_metric": 0.52, "objective": 0.55}
    full = render_brief(route, parent, ablation=AblationConfig(), **inputs)
    for sentinel in ("## Experiment memory", "## Evaluation feedback", "## Research plan & advisor guidance",
                     "advisor lesson sentinel", "Ordinal GBDT", "## Stagnation guidance",
                     "## Complementary program", "## Island archive", "## Other islands' active approaches",
                     "arc_hyp_1", "sib_hyp", "0.52", "0.01500", "prefix_length/>30", "check_solution.py", "rationale"):
        assert sentinel in full

    no_mem = render_brief(route, parent, ablation=AblationConfig(enable_memory=False), **inputs)
    assert "## Experiment memory" not in no_mem
    assert "## Other islands' active approaches" not in no_mem
    assert "arc_hyp_1" not in no_mem and "arc_axis_1" not in no_mem and "sib_hyp" not in no_mem
    assert "## Evaluation feedback" in no_mem and "## Research plan & advisor guidance" in no_mem
    assert "prefix_length/>30" in no_mem

    no_fb = render_brief(route, parent, ablation=AblationConfig(enable_feedback=False), **inputs)
    assert "## Evaluation feedback" not in no_fb
    assert "primary_metric" not in no_fb and "fold_std" not in no_fb and "0.52" not in no_fb and "0.51" not in no_fb
    assert "prefix_length/>30" not in no_fb
    assert "## Experiment memory" in no_fb and "## Research plan & advisor guidance" in no_fb

    no_plan = render_brief(route, parent, ablation=AblationConfig(enable_planning=False), **inputs)
    assert "## Research plan & advisor guidance" not in no_plan
    assert "advisor lesson sentinel" not in no_plan
    assert "## Stagnation guidance" not in no_plan
    assert "## Complementary program" not in no_plan
    assert "prefix_length/>30" not in no_plan
    assert "## Experiment memory" in no_plan and "## Evaluation feedback" in no_plan


@pytest.mark.parametrize(("direction", "mean", "expected"), [("minimize", 0.375, 0.4375), ("maximize", 0.625, 0.5625)])
def test_objective_and_acceptance_in_both_directions(direction, mean, expected):
    parent = {"objective": 0.5}
    candidate = {"mean_metric": mean, "fold_std": 0.25}
    assert objective(candidate, SearchConfig(), direction) == expected
    assert accepts(candidate, parent, SearchConfig(), direction)
    assert not accepts({**candidate, "fold_std": 0.75}, parent, SearchConfig(), direction)
    # Positive overfit_gap above overfit_margin penalizes objective in both directions; below margin is free.
    search = SearchConfig(acceptance_alpha=0.25, overfit_beta=0.10, overfit_margin=0.025)
    assert objective({**candidate, "overfit_gap": 0.02}, search, direction) == pytest.approx(expected)
    overfit_obj = objective({**candidate, "overfit_gap": 0.075}, search, direction)
    assert overfit_obj == pytest.approx(expected + Direction(direction).sign * 0.005)
    with pytest.raises(ValueError, match="Direction"):
        objective(candidate, SearchConfig(), "ascending")


def test_dynamic_stage1_pruner():
    search = SearchConfig(stage1_margin=0.15)
    parent = {"fold_metrics": [0.42]}
    pruner_routine = build_stage1_pruner({"reason": "routine"}, parent, 0.60, search, Direction.MINIMIZE)
    assert pruner_routine(0.60) is True
    assert pruner_routine(0.50) is False
    pruner_explore = build_stage1_pruner({"reason": "stagnation"}, parent, 0.60, search, Direction.MINIMIZE)
    assert pruner_explore(0.60) is False
    assert pruner_explore(0.76) is True
    pruner_max = build_stage1_pruner({"reason": "routine"}, {"fold_metrics": [0.85]}, 0.70, search, Direction.MAXIMIZE)
    assert pruner_max(0.68) is True
    assert pruner_max(0.75) is False


@pytest.mark.parametrize(("direction", "baseline_metric", "winner_metric"), [
    (Direction.MINIMIZE, 0.8, 0.2), (Direction.MAXIMIZE, 0.2, 0.8),
])
def test_winner_and_router_use_metric_direction(tmp_path, direction, baseline_metric, winner_metric):
    task = replace(load_task("pkdd15_taxi"), metric_name="AUC", direction=direction)
    store = Store(tmp_path / "state.db")
    store.initialize(**task.metadata())
    scores = {"primary_metric": baseline_metric, "mean_metric": baseline_metric, "fold_std": 0.0}
    store.register_baseline(scores, baseline_metric, 1)
    with store.connection(write=True) as conn:
        rejected = winner_metric - direction.sign * 0.1
        better_objective = winner_metric + direction.sign * 0.1
        weak_objective = baseline_metric + direction.sign * 0.1
        for solution, metric, adjusted, accepted in [
            ("winner.py", winner_metric, weak_objective, True),
            ("parent.py", better_objective, better_objective, True),
            ("rejected.py", rejected, rejected, False),
        ]:
            job_id = conn.execute("INSERT INTO jobs(state) VALUES ('done') RETURNING id").fetchone()[0]
            conn.execute("""INSERT INTO programs(job_id, island, generation, solution_path,
                         primary_metric, objective, accepted, active) VALUES (?, 0, 0, ?, ?, ?, ?, ?)""",
                         (job_id, solution, metric, adjusted, accepted, accepted))
    assert store.winner()["solution_path"] == "winner.py"
    route, parent_path, _ = choose_route(store, 1, SearchConfig(islands=1), AblationConfig(enable_feedback=False),
                                         task, None)
    assert parent_path == "parent.py"
    assert route.parent_id != store.winner()["id"]


def test_router_drops_baseline_dedupes_crossover_and_ranks_global_memory(tmp_path):
    import numpy as np
    from tasks.pkdd15_taxi.evaluate import log_residuals

    targets = np.full(6, 100.0)
    task = replace(load_task("pkdd15_taxi"), compute_residuals=lambda data, preds: log_residuals(targets, preds))
    store = Store(tmp_path / "state.db")
    store.initialize(**task.metadata())
    store.register_baseline({"primary_metric": 0.60, "mean_metric": 0.60, "fold_std": 0.0}, 0.60, 2)
    (tmp_path / "baseline").mkdir()
    (tmp_path / "baseline/solution.py").write_text("# base\n")

    def add_prog(island, metric, residual_vec, axis, delta, slices=None):
        sol = f"p_{island}_{metric:.3f}.py"
        oof = f"p_{island}_{metric:.3f}.npy"
        diag = f"p_{island}_{metric:.3f}.json" if slices is not None else None
        (tmp_path / sol).write_text(f"# {sol}\n")
        np.save(tmp_path / oof, np.expm1(np.log1p(targets) + residual_vec))
        if diag is not None:
            (tmp_path / diag).write_text(json.dumps({"slices": slices}))
        with store.connection(write=True) as conn:
            jid = conn.execute(
                "INSERT INTO jobs(state, island, reason) VALUES ('done', ?, 'routine') RETURNING id", (island,)
            ).fetchone()[0]
            pid = conn.execute(
                """INSERT INTO programs(job_id, island, generation, solution_path, oof_path, diagnostics_path,
                   primary_metric, mean_metric, fold_std, objective, accepted, active)
                   VALUES (?, ?, 0, ?, ?, ?, ?, ?, 0.0, ?, 1, 1) RETURNING id""",
                (jid, island, sol, oof, diag, metric, metric, metric),
            ).fetchone()[0]
            conn.execute(
                """INSERT INTO beliefs(job_id, island, generation, axis, hypothesis, rationale, status, accepted, delta)
                   VALUES (?, ?, 0, ?, ?, ?, 'evaluated', 1, ?)""",
                (jid, island, axis, f"hyp {axis}", f"rat {axis}", delta),
            )
            conn.execute("UPDATE islands SET last_status='evaluated' WHERE id=?", (island,))
            return pid

    p0 = add_prog(
        0, 0.42, np.array([0.4, 0.4, 0.2, 0.2, 0.0, 0.0]), "best_gbt", -0.005,
        slices={"prefix_length": {"1": {"count": 10, "rmsle": 0.50}, ">30": {"count": 10, "rmsle": 0.29}}},
    )
    p1 = add_prog(
        1, 0.44, np.array([0.0, 0.0, 0.2, 0.2, 0.4, 0.4]), "retrieval", -0.16,
        slices={"prefix_length": {"1": {"count": 10, "rmsle": 0.53}, ">30": {"count": 10, "rmsle": 0.25}}},
    )

    search = SearchConfig(islands=2, sampling_temperature=0.015, complementarity_gain=0.002, pro_coding=True)
    _, job_a = store.reserve(20, 20, islands=2)

    route_no_plan, _, brief_no_plan = choose_route(
        store, job_a, search, AblationConfig(enable_planning=False), task, None,
    )
    assert route_no_plan.partner_id is None and route_no_plan.reason == "routine"
    assert "## Complementary program" not in brief_no_plan
    with store.connection(write=True) as conn:
        conn.execute("UPDATE jobs SET partner_id=NULL, tier=NULL, reason=NULL WHERE id=?", (job_a,))

    route_a, _, brief_a = choose_route(store, job_a, search, AblationConfig(enable_feedback=False), task, None)
    assert route_a.parent_id == p0
    assert route_a.partner_id == p1
    assert route_a.tier == "pro" and route_a.reason == "crossover"
    assert '"axis": "baseline"' not in brief_a
    assert '"rationale": "rat best_gbt"' in brief_a
    mem_section = brief_a.split("## Experiment memory", 1)[1]
    assert mem_section.index('"best_gbt"') < mem_section.index('"retrieval"')

    # Default crossover_cooldown=2 blocks crossover when only 1 routine job elapsed after job_a.
    p1_new = add_prog(
        1, 0.41, np.array([0.0, 0.0, 0.1, 0.1, 0.45, 0.45]), "retrieval_v2", -0.03,
        slices={"prefix_length": {"1": {"count": 10, "rmsle": 0.52}, ">30": {"count": 10, "rmsle": 0.24}}},
    )
    assert p1_new != p1
    with store.connection(write=True) as conn:
        conn.execute("UPDATE jobs SET state='done' WHERE id=?", (job_a,))
        conn.execute("INSERT INTO jobs(state, island, reason) VALUES ('done', 0, 'routine')")
    _, job_b = store.reserve(20, 20, islands=2)
    with store.connection(write=True) as conn:
        conn.execute("UPDATE jobs SET island=0 WHERE id=?", (job_b,))
    route_b, _, _ = choose_route(store, job_b, search, AblationConfig(enable_feedback=False), task, None)
    assert route_b.parent_id == p0 and route_b.partner_id is None and route_b.reason == "routine"

    # Once job_b finishes (2 non-crossover jobs on island 0), crossover with new partner p1_new unlocks
    # and carries partner slice advantages when feedback is enabled.
    with store.connection(write=True) as conn:
        conn.execute("UPDATE jobs SET state='done' WHERE id=?", (job_b,))
    _, job_c = store.reserve(20, 20, islands=2)
    with store.connection(write=True) as conn:
        conn.execute("UPDATE jobs SET island=0 WHERE id=?", (job_c,))
    route_c, _, brief_c = choose_route(store, job_c, search, AblationConfig(), task, None)
    assert route_c.parent_id == p0 and route_c.partner_id == p1_new and route_c.reason == "crossover"
    assert "High-volume slices where the partner outperforms your parent" in brief_c
    assert '"slice": "prefix_length/>30"' in brief_c
    assert '"count": 10' in brief_c and '"share": 0.5' in brief_c
    assert '"partner_advantage": 0.05' in brief_c
    assert '"slice": "prefix_length/1"' not in brief_c
    assert "disjoint-split summary features" in brief_c

    # Verify routine Top-3 parent sampling favors Top-1 at ~85% (85/10/5 split).
    eligible = [
        {"id": 10, "diagnostics_path": None, "solution_path": None},
        {"id": 11, "diagnostics_path": None, "solution_path": None},
        {"id": 12, "diagnostics_path": None, "solution_path": None},
    ]
    rng = np.random.default_rng(12345)
    draws = [_select_parent(store, eligible, stagnation_due=False, rng=rng)[0]["id"] for _ in range(2000)]
    top1_share = sum(pid == 10 for pid in draws) / len(draws)
    assert 0.81 <= top1_share <= 0.89


def test_replan_prompt_includes_champion_code_duration_and_oof_correlations(tmp_path):
    import numpy as np
    from tasks.pkdd15_taxi.evaluate import log_residuals

    targets = np.full(6, 100.0)
    task = replace(load_task("pkdd15_taxi"), compute_residuals=lambda data, preds: log_residuals(targets, preds))
    store = Store(tmp_path / "state.db")
    store.initialize(**task.metadata())
    store.register_baseline({"primary_metric": 0.60, "mean_metric": 0.60, "fold_std": 0.0}, 0.60, 2)
    (tmp_path / "baseline").mkdir()
    (tmp_path / "baseline/solution.py").write_text("# baseline\n")
    (tmp_path / "p0.py").write_text("def fit_and_predict(train_df, val_df, test_df=None):\n    # SENTINEL_ISLAND_0\n    pass\n")
    (tmp_path / "p1.py").write_text("def fit_and_predict(train_df, val_df, test_df=None):\n    # SENTINEL_ISLAND_1\n    pass\n")
    np.save(tmp_path / "oof0.npy", np.expm1(np.log1p(targets) + np.array([0.4, 0.4, 0.2, 0.2, 0.0, 0.0])))
    np.save(tmp_path / "oof1.npy", np.expm1(np.log1p(targets) + np.array([0.0, 0.0, 0.2, 0.2, 0.4, 0.4])))
    (tmp_path / "diag0.json").write_text(json.dumps({
        "overfit_gap": 0.015,
        "slices": {"prefix_length": {"1": {"count": 10, "rmsle": 0.51}, ">30": {"count": 10, "rmsle": 0.25}}},
    }))
    (tmp_path / "diag1.json").write_text(json.dumps({
        "overfit_gap": 0.010,
        "slices": {"prefix_length": {"1": {"count": 10, "rmsle": 0.49}, ">30": {"count": 10, "rmsle": 0.28}}},
    }))
    with store.connection(write=True) as conn:
        for isl, sol, oof, diag, metric, dur in [
            (0, "p0.py", "oof0.npy", "diag0.json", 0.42, 125.4),
            (1, "p1.py", "oof1.npy", "diag1.json", 0.43, 310.2),
        ]:
            jid = conn.execute(
                "INSERT INTO jobs(state, island, status, accepted, result, finished_order) VALUES ('done', ?, 'evaluated', 1, ?, ?) RETURNING id",
                (isl, json.dumps({"status": "evaluated", "duration_s": dur}), isl + 1),
            ).fetchone()[0]
            conn.execute(
                """INSERT INTO programs(job_id, island, generation, solution_path, oof_path, diagnostics_path,
                   primary_metric, mean_metric, fold_std, objective, accepted, active)
                   VALUES (?, ?, 0, ?, ?, ?, ?, ?, 0.01, ?, 1, 1)""",
                (jid, isl, sol, oof, diag, metric, metric, metric),
            )
            conn.execute(
                """INSERT INTO beliefs(job_id, island, generation, axis, hypothesis, rationale, status, accepted, delta)
                   VALUES (?, ?, 0, 'model', ?, 'r', 'evaluated', 1, -0.1)""",
                (jid, isl, f"island {isl} hyp"),
            )
            conn.execute("UPDATE islands SET last_status='evaluated' WHERE id=?", (isl,))
    cfg = Config(
        task="pkdd15_taxi",
        models=ModelsConfig(flash=load_model_spec("gpt62_sol_high"), pro=None),
        search=SearchConfig(islands=2, max_evaluations=20),
        ablation=AblationConfig(),
        execution=ExecutionConfig(),
    )
    prompt = build_plan_prompt(store, cfg, task, trigger="milestone", data=object())
    assert "## Cross-island slice comparison (ranked by sample-weighted impact)" in prompt
    assert "## Current cross-island residual ensemble" in prompt
    assert "## Pairwise champion OOF correlations" in prompt
    assert "## Champion code excerpts" in prompt
    assert "SENTINEL_ISLAND_0" in prompt and "SENTINEL_ISLAND_1" in prompt
    assert '"duration_s": 125.4' in prompt and '"duration_s": 310.2' in prompt
    assert '"n_evals": 1' in prompt
    assert '"islands": [0, 1]' in prompt
    assert '"slice": "prefix_length/>30"' in prompt
    assert '"best_island": 0' in prompt and '"spread": 0.03' in prompt
    assert '"weights_by_island": {"0": 0.5, "1": 0.5}' in prompt
    assert '"ensemble_gain":' in prompt

    # Tiny tail slices (<50 rows and <3% share) are filtered out; remaining slices rank by sample-weighted impact.
    weighted_summaries = [
        {
            "island": 0,
            "slices": {
                "prefix_length": {
                    "1": {"count": 19, "rmsle": 0.95},
                    "2-10": {"count": 232, "rmsle": 0.58},
                    ">30": {"count": 1061, "rmsle": 0.30},
                }
            },
        },
        {
            "island": 1,
            "slices": {
                "prefix_length": {
                    "1": {"count": 19, "rmsle": 0.65},
                    "2-10": {"count": 232, "rmsle": 0.55},
                    ">30": {"count": 1061, "rmsle": 0.28},
                }
            },
        },
    ]
    w_comp = _slice_comparison(weighted_summaries, "RMSLE", Direction.MINIMIZE)
    assert [row["slice"] for row in w_comp] == ["prefix_length/>30", "prefix_length/2-10"]
    assert w_comp[0]["count"] == 1061 and w_comp[0]["share"] == pytest.approx(1061 / 1312, abs=1e-4)
    w_gaps = _partner_slice_gaps(weighted_summaries[0], weighted_summaries[1], "RMSLE", Direction.MINIMIZE)
    assert [row["slice"] for row in w_gaps] == ["prefix_length/>30", "prefix_length/2-10"]
    assert w_gaps[0]["count"] == 1061

    # High-count rare slices (count >= 50 even if share < 3%, e.g. large-N multiclass tasks) are retained,
    # and maximize-direction tasks (e.g. Prudential QWK + auxiliary Response MAE) compute slice spreads/gaps properly.
    max_summaries = [
        {"island": 0, "slices": {"BMI": {"<0.38": {"count": 15000, "qwk": 0.62}, ">=0.56": {"count": 45000, "qwk": 0.64}},
                                 "Response": {"3": {"count": 1000, "mae": 1.40}, "8": {"count": 59000, "mae": 0.50}}}},
        {"island": 1, "slices": {"BMI": {"<0.38": {"count": 15000, "qwk": 0.67}, ">=0.56": {"count": 45000, "qwk": 0.64}},
                                 "Response": {"3": {"count": 1000, "mae": 1.15}, "8": {"count": 59000, "mae": 0.50}}}},
    ]
    comp = _slice_comparison(max_summaries, "QWK", Direction.MAXIMIZE)
    assert comp[0]["slice"] == "BMI/<0.38" and comp[0]["best_island"] == 1 and comp[0]["spread"] == pytest.approx(0.05)
    assert comp[1]["slice"] == "Response/3" and comp[1]["best_island"] == 1 and comp[1]["spread"] == pytest.approx(0.25)
    assert comp[1]["count"] == 1000
    gaps = _partner_slice_gaps(max_summaries[0], max_summaries[1], "QWK", Direction.MAXIMIZE)
    assert [g["slice"] for g in gaps] == ["BMI/<0.38", "Response/3"]
    assert gaps[0]["partner_advantage"] == pytest.approx(0.05)
    assert gaps[1]["partner_advantage"] == pytest.approx(0.25)


def test_memory_truncation_and_reset_guidance(tmp_path):
    task = load_task("pkdd15_taxi")
    store = Store(tmp_path / "state.db")
    store.initialize(**task.metadata())
    store.register_baseline({"primary_metric": 0.60, "mean_metric": 0.60, "fold_std": 0.0}, 0.60, 2)
    (tmp_path / "baseline").mkdir()
    (tmp_path / "baseline/solution.py").write_text("# base\n")
    long_hyp = "A" * 100 + "\n\n" + "B" * 300
    with store.connection(write=True) as conn:
        jid = conn.execute("INSERT INTO jobs(state, island, reason) VALUES ('done', 0, 'routine') RETURNING id").fetchone()[0]
        conn.execute(
            """INSERT INTO programs(job_id, island, generation, solution_path, primary_metric, mean_metric,
               fold_std, objective, accepted, active) VALUES (?, 0, 0, 'baseline/solution.py', 0.45, 0.45, 0.0, 0.45, 1, 1)""",
            (jid,),
        )
        conn.execute(
            """INSERT INTO beliefs(job_id, island, generation, axis, hypothesis, rationale, status, accepted, delta)
               VALUES (?, 0, 0, 'features', ?, 'short rationale', 'evaluated', 1, -0.15)""",
            (jid, long_hyp),
        )
        conn.execute("UPDATE islands SET generation=1, last_status='reset' WHERE id=0")

    search = SearchConfig(islands=2)
    _, job_reset = store.reserve(10, 10, islands=2)
    with store.connection(write=True) as conn:
        conn.execute("UPDATE jobs SET island=0 WHERE id=?", (job_reset,))
    route, _, brief = choose_route(store, job_reset, search, AblationConfig(enable_feedback=False), task, None)
    assert route.reason == "reset"
    assert "Autonomously choose a strong, clean modeling paradigm" in brief
    assert "B" * 250 not in brief
    assert "..." in brief
    stag_brief = render_brief(
        Route(0, 1, 1, None, "pro", "stagnation"),
        {"primary_metric": 0.45, "objective": 0.45},
        metric_name="RMSLE",
        memory={"island_recent": [], "global_confirmed": []},
        diagnostics=None,
        partner_source=None,
        ablation=AblationConfig(),
    )
    assert "## Stagnation guidance" in stag_brief


def test_autonomous_sibling_visibility_during_staggered_cold_start(tmp_path):
    task = load_task("pkdd15_taxi")
    store = Store(tmp_path / "state.db")
    store.initialize(**task.metadata())
    store.register_baseline({"primary_metric": 0.60, "mean_metric": 0.60, "fold_std": 0.0}, 0.60, 3)
    (tmp_path / "baseline").mkdir()
    (tmp_path / "baseline/solution.py").write_text("# base\n")

    state0, job0 = store.reserve(10, 10, islands=3, stagger_cold_start=True)
    assert state0 == "reserved"
    assert store.reserve(10, 10, islands=3, stagger_cold_start=True) == ("wait", None)

    search = SearchConfig(islands=3)
    route0, _, brief0 = choose_route(store, job0, search, AblationConfig(enable_feedback=False), task, None)
    assert route0.island == 0 and route0.reason == "cold_start"
    assert "Autonomously choose a strong, clean modeling paradigm" in brief0

    store.enqueue(
        job0,
        {"island": 0, "generation": 0, "parent_id": 1, "partner_id": None, "tier": "flash", "reason": "cold_start"},
        "baseline/solution.py",
        {"axis": "tree_family", "hypothesis": "Gradient boosted tree over spatial features",
         "rationale": "baseline", "expected_slice_impact": "all"},
        {"input_tokens": 10, "output_tokens": 10, "cost_usd": 0.0, "simulated": True},
        None,
    )
    state1, job1 = store.reserve(10, 10, islands=3, stagger_cold_start=True)
    assert state1 == "reserved"
    route1, _, brief1 = choose_route(store, job1, search, AblationConfig(enable_feedback=False), task, None)
    assert route1.island == 1 and route1.reason == "cold_start"
    assert "## Other islands' active approaches" in brief1
    assert '"axis": "tree_family"' in brief1
    assert '"status": "in_flight"' in brief1
    assert "structurally distinct modeling paradigm" in brief1


@pytest.mark.parametrize("name", ["../pkdd15_taxi", "/pkdd15_taxi", "pkdd15.taxi", "PKDD15", "", None])
def test_reject_invalid_task_names(name):
    with pytest.raises(ValueError, match="Invalid task name"):
        load_task(name)


def test_reject_unknown_task():
    with pytest.raises(FileNotFoundError, match="Unknown task"):
        load_task("unregistered")


def test_reject_incomplete_task_and_invalid_direction(tmp_path, monkeypatch):
    import tasks

    fixture = tmp_path / "invalid_task"
    (fixture / "baseline").mkdir(parents=True)
    monkeypatch.setattr(tasks, "__file__", str(tmp_path / "__init__.py"))
    monkeypatch.setattr(tasks, "__path__", [str(tmp_path)])
    (fixture / "__init__.py").write_text('metric_name = "AUC"\ndirection = "ascending"\n')
    (fixture / "baseline/solution.py").touch()
    with pytest.raises(FileNotFoundError, match="program.md"):
        load_task("invalid_task")
    (fixture / "program.md").touch()
    with pytest.raises(ValueError, match="Direction"):
        load_task("invalid_task")
