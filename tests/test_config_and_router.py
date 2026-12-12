from copy import deepcopy
from dataclasses import asdict, replace
import json
from pathlib import Path
import subprocess

import pytest

from autoresearch.agent_adapter import PiAgentAdapter
from autoresearch.config import (
    AblationConfig,
    ExecutionConfig,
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
from autoresearch.router import (
    Route,
    accepts,
    choose_route,
    model_route,
    objective,
    render_brief,
    uses_pro_model,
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

    monkeypatch.delenv("FLASH_LLM_API_KEY")
    with pytest.raises(ValueError, match="FLASH_LLM_API_KEY"):
        model.resolve_runtime()
    with pytest.raises(ValueError, match="Invalid environment"):
        replace(model, base_url_env="invalid-name")
    with pytest.raises(ValueError, match="max_tokens"):
        replace(model, max_tokens=0)


def test_pi_adapter_retries_transient_failure_and_resets_workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("FLASH_LLM_BASE_URL", "https://os.example/v1")
    monkeypatch.setenv("FLASH_LLM_API_KEY", "local-key")
    model = load_model_spec("qwen4_35b_a3b")
    (tmp_path / "round_brief.md").write_text("Improve baseline")
    ws = tmp_path / "workspace"
    ws.mkdir()
    (ws / "solution.py").write_text("# original\n")
    calls = {"count": 0, "saw_original_on_retry": False}

    class FlakyPopen:
        def __init__(self, cmd, *, cwd, env, stdout, stderr, text, start_new_session):
            calls["count"] += 1
            self.pid = 99990 + calls["count"]
            if calls["count"] == 1:
                (cwd / "workspace" / "solution.py").write_text("# corrupted partial edit\n")
                (cwd / "workspace" / "hypothesis.json").write_text("{broken")
                self.returncode = 1
            else:
                calls["saw_original_on_retry"] = (
                    (cwd / "workspace" / "solution.py").read_text() == "# original\n"
                    and not (cwd / "workspace" / "hypothesis.json").exists()
                )
                self.returncode = 0

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def communicate(self, timeout=None):
            if self.returncode:
                return ("", "502 Bad Gateway")
            return ('{"usage": {"input_tokens": 50, "output_tokens": 20, "cost_usd": 0.001}}\n', "")

    monkeypatch.setattr(subprocess, "Popen", FlakyPopen)
    adapter = PiAgentAdapter(max_retries=2, retry_delay_s=0.0)
    trace_dir = tmp_path / "trace"
    result = adapter.propose(tmp_path, model, round_id=7, trace_dir=trace_dir)
    assert calls["count"] == 2
    assert calls["saw_original_on_retry"] is True
    assert result.output_tokens == 20
    meta = json.loads((trace_dir / "agent_meta.json").read_text())
    assert meta["attempts"] == 2


def test_config_models_tasks_and_strict_cli(tmp_path):
    with pytest.raises(ValueError, match="acceptance_alpha"):
        SearchConfig(acceptance_alpha=float("nan"))
    with pytest.raises(ValueError, match="num_agents"):
        SearchConfig(num_agents=True)
    with pytest.raises(ValueError, match="complementarity_gain"):
        SearchConfig(complementarity_gain=-0.1)
    with pytest.raises(ValueError, match="sampling_temperature"):
        SearchConfig(sampling_temperature=0.0)
    with pytest.raises(ValueError, match="island_top_k"):
        SearchConfig(island_top_k=0)
    with pytest.raises(ValueError, match="routing_mode"):
        SearchConfig(routing_mode="turbo")
    with pytest.raises(ValueError, match="pro_cooldown"):
        SearchConfig(pro_cooldown=-1)
    assert SearchConfig(pro_cooldown=0).pro_cooldown == 0
    assert SearchConfig(islands=1, num_agents=4, num_evaluators=2).max_pending_jobs == 1
    assert SearchConfig(islands=4, num_agents=4, num_evaluators=2).max_pending_jobs == 5
    assert ExecutionConfig(timeout_s=60).smoke_timeout_s == 30
    assert ExecutionConfig(timeout_s=300).smoke_timeout_s == 75
    assert ExecutionConfig(timeout_s=1200).smoke_timeout_s == 120
    with pytest.raises(ValueError, match="enable_memory"):
        AblationConfig(enable_memory="false")

    taxi = load_task_spec("pkdd15_taxi")
    assert taxi.task == "pkdd15_taxi"
    assert taxi.prepared_dir == "data/prepared"
    assert taxi.timeout_s == 1200

    pru = load_task_spec("prudential_life")
    assert pru.task == "prudential_life"
    assert pru.prepared_dir == "data/prudential/prepared"
    assert pru.timeout_s == 300
    assert pru.stage1_margin == 0.08

    ds = load_model_spec("deepseek_v4_flash")
    assert ds.model_id == "auto/deepseek-v4.1-flash"
    assert ds.reasoning_effort == "high"
    with pytest.raises(FileNotFoundError, match="Unknown model profile"):
        load_model_spec("nonexistent_model")

    parser = build_parser()
    # Missing required flags must fail fast instead of using hidden defaults.
    with pytest.raises(SystemExit):
        parser.parse_args(["--task", "prudential_life", "--exp-id", "incomplete"])

    args = parser.parse_args([
        "--task", "prudential_life",
        "--exp-id", "pru-test",
        "--pro-model", "deepseek_v4_flash",
        "--flash-model", "qwen4_35b_a3b",
        "--pro-effort", "medium",
        "--flash-effort", "high",
        "--routing-mode", "flash_first",
        "--islands", "4",
        "--agents", "4",
        "--evaluators", "2",
        "--max-evaluations", "50",
        "--reset-every", "25",
        "--timeout-s", "180",
        "--no-memory",
        "--no-feedback",
        "--no-planning",
    ])
    composed = config_from_args(args, env_path=tmp_path / ".env")
    assert composed.task == "prudential_life"
    assert composed.models.pro.model_id == "auto/deepseek-v4.1-flash"
    assert composed.models.pro.reasoning_effort == "medium"
    assert composed.models.flash.model_id == "ninfer/Qwen4-35B-A3B-NVFP4"
    assert composed.models.flash.reasoning_effort == "high"
    assert (composed.search.islands, composed.search.num_agents, composed.search.num_evaluators,
            composed.search.max_pending_jobs, composed.search.max_evaluations,
            composed.search.reset_every) == (4, 4, 2, 5, 50, 25)
    assert composed.search.routing_mode == "flash_first"
    assert composed.execution.timeout_s == 180 and composed.execution.smoke_timeout_s == 45
    assert composed.ablation == AblationConfig(enable_memory=False, enable_feedback=False, enable_planning=False)

    # flash_only does not require --pro-model.
    fo_args = parser.parse_args([
        "--task", "prudential_life",
        "--exp-id", "pru-fo",
        "--flash-model", "qwen4_35b_a3b",
        "--routing-mode", "flash_only",
        "--islands", "4",
        "--agents", "4",
        "--evaluators", "2",
        "--max-evaluations", "50",
    ])
    fo_cfg = config_from_args(fo_args, env_path=tmp_path / ".env")
    assert fo_cfg.models.pro is None
    assert fo_cfg.search.reset_every == 25

    # standard / flash_first require --pro-model.
    missing_pro_args = parser.parse_args([
        "--task", "prudential_life",
        "--exp-id", "pru-missing-pro",
        "--flash-model", "qwen4_35b_a3b",
        "--routing-mode", "flash_first",
        "--islands", "4",
        "--agents", "4",
        "--evaluators", "2",
        "--max-evaluations", "50",
    ])
    with pytest.raises(ValueError, match="--pro-model is required"):
        config_from_args(missing_pro_args, env_path=tmp_path / ".env")

    # --pro-effort without --pro-model fails cleanly.
    orphan_effort_args = parser.parse_args([
        "--task", "prudential_life",
        "--exp-id", "pru-effort",
        "--flash-model", "qwen4_35b_a3b",
        "--pro-effort", "high",
        "--routing-mode", "flash_only",
        "--islands", "1",
        "--agents", "1",
        "--evaluators", "1",
        "--max-evaluations", "10",
    ])
    with pytest.raises(ValueError, match="--pro-effort requires --pro-model"):
        config_from_args(orphan_effort_args, env_path=tmp_path / ".env")


def test_campaign_extension_only_changes_budget_and_workers(tmp_path):
    cfg = build_config(
        task="pkdd15_taxi",
        flash_model="qwen4_35b_a3b",
        pro_model="claude_opus_5_5",
        routing_mode="standard",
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
    for key, value in (("islands", 2), ("stagnation_threshold", 4), ("routing_mode", "flash_first")):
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
    ("evaluated", 3, None, ("pro", "stagnation")),
    ("stage1_pruned", 0, None, ("pro", "prune")),
    ("reset", 0, None, ("pro", "reset")),
    ("evaluated", 0, 5, ("pro", "crossover")),
    ("evaluated", 0, None, ("flash", "routine")),
])
def test_model_routes_standard(status, stagnation, partner, expected):
    island = {"last_status": status, "stagnation": stagnation}
    assert model_route(island, partner, SearchConfig(routing_mode="standard")) == expected


@pytest.mark.parametrize(("status", "stagnation", "partner", "expected"), [
    (None, 0, None, ("pro", "cold_start")),
    ("reset", 0, None, ("pro", "reset")),
    ("stage1_pruned", 1, None, ("flash", "routine")),
    ("evaluated", 0, 5, ("flash", "crossover")),
    ("evaluated", 2, None, ("flash", "routine")),
    ("evaluated", 3, None, ("pro", "stagnation")),
    ("evaluated", 3, 5, ("pro", "stagnation")),
    ("evaluated", 4, None, ("flash", "routine")),
    ("evaluated", 5, 5, ("flash", "crossover")),
    ("evaluated", 7, None, ("flash", "routine")),
    ("evaluated", 8, None, ("pro", "stagnation")),
])
def test_model_routes_flash_first_and_flash_only(status, stagnation, partner, expected):
    island = {"last_status": status, "stagnation": stagnation}
    flash_first = SearchConfig(routing_mode="flash_first", stagnation_threshold=3, pro_cooldown=4)
    assert model_route(island, partner, flash_first) == expected

    # flash_only pins tier to flash while keeping real reason
    expected_flash_only = ("flash", expected[1])
    flash_only = SearchConfig(routing_mode="flash_only", stagnation_threshold=3, pro_cooldown=4)
    assert model_route(island, partner, flash_only) == expected_flash_only

    assert uses_pro_model(flash_first) is True
    assert uses_pro_model(flash_only) is False

    # Zero cooldown escalates every stagnant round in flash_first
    no_cooldown = SearchConfig(routing_mode="flash_first", stagnation_threshold=3, pro_cooldown=0)
    assert model_route({"last_status": "evaluated", "stagnation": 4}, None, no_cooldown) == ("pro", "stagnation")


def test_ablation_removes_blocks_without_leaks():
    route = Route(0, 0, 1, 2, "pro", "stagnation")
    inputs = dict(
        metric_name="RMSLE",
        memory={"island_recent": [{"hypothesis": "memory sentinel"}], "global_confirmed": []},
        diagnostics={"feedback sentinel": 0.25},
        partner_source="partner sentinel",
        island_archive=[
            {"program_id": 1, "primary_metric": 0.52, "fold_std": 0.01, "axis": "arc_axis_1", "hypothesis": "arc_hyp_1"},
            {"program_id": 2, "primary_metric": 0.55, "fold_std": 0.02, "axis": "arc_axis_2", "hypothesis": "arc_hyp_2"},
        ],
        other_islands=[{"island": 1, "primary_metric": 0.51, "axis": "sib_axis", "hypothesis": "sib_hyp"}],
        partner_blend=(0.6, 0.015),
        has_check_script=True,
    )
    parent = {"primary_metric": 0.52, "objective": 0.55}
    full = render_brief(route, parent, ablation=AblationConfig(), **inputs)
    for sentinel in ("## Experiment memory", "## Evaluation feedback", "## Planning", "## Stagnation guidance",
                     "## Complementary program", "## Island archive", "## Other islands' active approaches",
                     "arc_hyp_1", "sib_hyp", "0.52", "0.01500", "check_solution.py"):
        assert sentinel in full

    # Disabling memory strips Experiment memory, Other islands, and archive axis/hypothesis
    no_mem = render_brief(route, parent, ablation=AblationConfig(enable_memory=False), **inputs)
    assert "## Experiment memory" not in no_mem
    assert "## Other islands' active approaches" not in no_mem
    assert "arc_hyp_1" not in no_mem and "arc_axis_1" not in no_mem and "sib_hyp" not in no_mem
    assert "## Evaluation feedback" in no_mem and "## Planning" in no_mem and "## Island archive" in no_mem

    # Disabling feedback strips Evaluation feedback and primary_metric/fold_std from archive & other islands
    no_fb = render_brief(route, parent, ablation=AblationConfig(enable_feedback=False), **inputs)
    assert "## Evaluation feedback" not in no_fb
    assert "primary_metric" not in no_fb and "fold_std" not in no_fb and "0.52" not in no_fb and "0.51" not in no_fb
    assert "## Experiment memory" in no_fb and "## Planning" in no_fb and "arc_hyp_1" in no_fb and "sib_hyp" in no_fb

    # Disabling planning strips Planning, Stagnation guidance, AND Complementary program
    no_plan = render_brief(route, parent, ablation=AblationConfig(enable_planning=False), **inputs)
    assert "## Planning" not in no_plan
    assert "## Stagnation guidance" not in no_plan
    assert "## Complementary program" not in no_plan
    assert "## Experiment memory" in no_plan and "## Evaluation feedback" in no_plan


@pytest.mark.parametrize(("direction", "mean", "expected"), [("minimize", 0.375, 0.4375), ("maximize", 0.625, 0.5625)])
def test_objective_and_acceptance_in_both_directions(direction, mean, expected):
    parent = {"objective": 0.5}
    candidate = {"mean_metric": mean, "fold_std": 0.25}
    assert objective(candidate, SearchConfig(), direction) == expected
    assert accepts(candidate, parent, SearchConfig(), direction)
    assert not accepts({**candidate, "fold_std": 0.75}, parent, SearchConfig(), direction)
    with pytest.raises(ValueError, match="Direction"):
        objective(candidate, SearchConfig(), "ascending")


def test_dynamic_stage1_pruner():
    search = SearchConfig(stage1_margin=0.15)
    parent = {"fold_metrics": [0.42]}
    # Routine tightens around parent (0.42 + 0.15 = 0.57)
    pruner_routine = build_stage1_pruner({"reason": "routine"}, parent, 0.60, search, Direction.MINIMIZE)
    assert pruner_routine(0.60) is True
    assert pruner_routine(0.50) is False
    # Structural turn (stagnation/crossover) stays lenient relative to baseline (0.60 + 0.15 = 0.75)
    pruner_explore = build_stage1_pruner({"reason": "stagnation"}, parent, 0.60, search, Direction.MINIMIZE)
    assert pruner_explore(0.60) is False
    assert pruner_explore(0.76) is True
    # Maximize direction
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

    def add_prog(island, metric, residual_vec, axis, delta):
        sol = f"p_{island}_{metric:.3f}.py"
        oof = f"p_{island}_{metric:.3f}.npy"
        (tmp_path / sol).write_text(f"# {sol}\n")
        np.save(tmp_path / oof, np.expm1(np.log1p(targets) + residual_vec))
        with store.connection(write=True) as conn:
            jid = conn.execute(
                "INSERT INTO jobs(state, island, reason) VALUES ('done', ?, 'routine') RETURNING id", (island,)
            ).fetchone()[0]
            pid = conn.execute(
                """INSERT INTO programs(job_id, island, generation, solution_path, oof_path,
                   primary_metric, mean_metric, fold_std, objective, accepted, active)
                   VALUES (?, ?, 0, ?, ?, ?, ?, 0.0, ?, 1, 1) RETURNING id""",
                (jid, island, sol, oof, metric, metric, metric),
            ).fetchone()[0]
            conn.execute(
                "INSERT INTO beliefs VALUES (?, ?, 0, ?, ?, 'evaluated', 1, ?)",
                (jid, island, axis, f"hyp {axis}", delta),
            )
            conn.execute("UPDATE islands SET last_status='evaluated' WHERE id=?", (island,))
            return pid

    p0 = add_prog(0, 0.42, np.array([0.4, 0.4, 0.2, 0.2, 0.0, 0.0]), "best_gbt", -0.005)
    p1 = add_prog(1, 0.44, np.array([0.0, 0.0, 0.2, 0.2, 0.4, 0.4]), "retrieval", -0.16)

    search = SearchConfig(islands=2, sampling_temperature=0.015, complementarity_gain=0.002)
    _, job_a = store.reserve(20, 20, islands=2)

    # Disabling planning also suppresses complementary crossover partner selection in choose_route
    route_no_plan, _, brief_no_plan = choose_route(
        store, job_a, search, AblationConfig(enable_planning=False), task, None,
    )
    assert route_no_plan.partner_id is None and route_no_plan.reason == "routine"
    assert "## Complementary program" not in brief_no_plan
    with store.connection(write=True) as conn:
        conn.execute("UPDATE jobs SET partner_id=NULL, tier=NULL, reason=NULL WHERE id=?", (job_a,))

    route_flash_xover, _, _ = choose_route(
        store, job_a, replace(search, routing_mode="flash_first"), AblationConfig(enable_feedback=False), task, None,
    )
    assert route_flash_xover.parent_id == p0
    assert route_flash_xover.partner_id == p1
    assert route_flash_xover.tier == "flash" and route_flash_xover.reason == "crossover"
    with store.connection(write=True) as conn:
        conn.execute("UPDATE jobs SET partner_id=NULL, tier=NULL, reason=NULL WHERE id=?", (job_a,))
    route_a, _, brief_a = choose_route(store, job_a, search, AblationConfig(enable_feedback=False), task, None)
    assert route_a.parent_id == p0
    assert route_a.partner_id == p1
    assert route_a.tier == "pro" and route_a.reason == "crossover"
    assert '"axis": "baseline"' not in brief_a
    # global_confirmed should put best objective (0.42, delta=-0.005) ahead of larger early jump (0.44, delta=-0.16)
    mem_section = brief_a.split("## Experiment memory", 1)[1]
    assert mem_section.index('"best_gbt"') < mem_section.index('"retrieval"')

    # Mark job_a done and a routine job in between so consecutive-crossover guard clears; same (p0, p1) must NOT repeat
    with store.connection(write=True) as conn:
        conn.execute("UPDATE jobs SET state='done' WHERE id=?", (job_a,))
        conn.execute("INSERT INTO jobs(state, island, reason) VALUES ('done', 0, 'routine')")
    _, job_b = store.reserve(20, 20, islands=2)
    with store.connection(write=True) as conn:
        conn.execute("UPDATE jobs SET island=0 WHERE id=?", (job_b,))
    route_b, _, _ = choose_route(store, job_b, search, AblationConfig(enable_feedback=False), task, None)
    assert route_b.parent_id == p0
    assert route_b.partner_id is None
    assert route_b.reason == "routine"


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
            "INSERT INTO beliefs VALUES (?, 0, 0, 'features', ?, 'evaluated', 1, -0.15)",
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

    # Reserve I0 in staggered cold-start mode; I1 must wait until I0 writes its hypothesis.
    state0, job0 = store.reserve(10, 10, islands=3, stagger_cold_start=True)
    assert state0 == "reserved"
    assert store.reserve(10, 10, islands=3, stagger_cold_start=True) == ("wait", None)

    search = SearchConfig(islands=3)
    route0, _, brief0 = choose_route(store, job0, search, AblationConfig(enable_feedback=False), task, None)
    assert route0.island == 0 and route0.reason == "cold_start"
    assert "Autonomously choose a strong, clean modeling paradigm" in brief0

    store.enqueue(
        job0,
        {"island": 0, "generation": 0, "parent_id": 1, "partner_id": None, "tier": "pro", "reason": "cold_start"},
        "baseline/solution.py",
        {"axis": "tree_family", "hypothesis": "Gradient boosted tree over spatial features",
         "last_round_diagnosis": "baseline", "expected_slice_impact": "all"},
        {"input_tokens": 10, "output_tokens": 10, "cost_usd": 0.0, "simulated": True},
        None,
    )
    # Once I0 is enqueued (still pending, not yet evaluated), I1 can reserve and sees I0's approach!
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
