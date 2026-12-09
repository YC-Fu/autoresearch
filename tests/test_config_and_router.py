from dataclasses import replace

import pytest

from autoresearch.agent_adapter import PiAgentAdapter
from autoresearch.config import ROOT, AblationConfig, SearchConfig, load_config
from autoresearch.db import Store
from autoresearch.metrics import Direction
from autoresearch.router import Route, accepts, choose_route, model_route, objective, render_brief
from autoresearch.task import load_task


def test_env_and_pi_runtime(tmp_path, monkeypatch):
    monkeypatch.delenv("FAST_LLM_API_KEY", raising=False)
    monkeypatch.setenv("FAST_LLM_BASE_URL", "https://os.example/v1")
    path = tmp_path / ".env"
    path.write_text('FAST_LLM_BASE_URL=https://dotenv.example/v1\nFAST_LLM_API_KEY="local-key"\n')
    model = load_config(ROOT / "configs/default.yaml", path).models.fast
    adapter = PiAgentAdapter()
    assert adapter.validate_endpoint(model) is None
    assert adapter.build_runtime_env(model) == {
        "OPENAI_BASE_URL": "https://os.example/v1", "OPENAI_API_KEY": "local-key",
        "PI_MODEL_ID": "qwen4-35b-a3b-nvfp4", "PI_REASONING_EFFORT": "medium", "PI_TIMEOUT_S": "120",
    }
    with pytest.raises(NotImplementedError, match="not implemented"):
        adapter.propose(tmp_path, model, round_id=1)
    monkeypatch.delenv("FAST_LLM_API_KEY")
    with pytest.raises(ValueError, match="FAST_LLM_API_KEY"):
        model.resolve_runtime()
    with pytest.raises(ValueError, match="Invalid environment"):
        replace(model, base_url_env="invalid-name")


def test_config_invalid_and_presets(tmp_path):
    with pytest.raises(ValueError, match="acceptance_alpha"):
        SearchConfig(acceptance_alpha=float("nan"))
    with pytest.raises(ValueError, match="num_samplers"):
        SearchConfig(num_samplers=True)
    with pytest.raises(ValueError, match="enable_memory"):
        AblationConfig(enable_memory="false")
    config = load_config(ROOT / "configs/parallel.yaml", tmp_path / ".env")
    assert config.task == "pkdd15_taxi"
    assert (config.search.num_samplers, config.search.num_evaluators, config.search.max_pending_jobs) == (2, 2, 2)
    assert load_config(ROOT / "configs/ablation_single_island.yaml", tmp_path / ".env").search.islands == 1
    for axis in ("memory", "feedback", "planning"):
        config = load_config(ROOT / f"configs/ablation_no_{axis}.yaml", tmp_path / ".env")
        assert getattr(config.ablation, f"enable_{axis}") is False
    cyclic = tmp_path / "cyclic.yaml"
    cyclic.write_text("extends: cyclic.yaml\n")
    with pytest.raises(ValueError, match="Cyclic YAML"):
        load_config(cyclic, tmp_path / ".env")


@pytest.mark.parametrize(("status", "stagnation", "partner", "expected"), [
    (None, 0, None, ("strong", "cold_start")),
    ("evaluated", 2, None, ("strong", "stagnation")),
    ("stage1_pruned", 0, None, ("strong", "prune")),
    ("reset", 0, None, ("strong", "reset")),
    ("evaluated", 0, 5, ("strong", "crossover")),
    ("evaluated", 0, None, ("fast", "routine")),
])
def test_model_routes(status, stagnation, partner, expected):
    island = {"last_status": status, "stagnation": stagnation}
    assert model_route(island, partner, SearchConfig(), AblationConfig()) == expected
    assert model_route(island, partner, SearchConfig(), AblationConfig(strong_model_escalation=False)) == ("fast", "fast_only")


def test_ablation_removes_blocks():
    route = Route(0, 0, 1, 2, "strong", "crossover")
    inputs = dict(metric_name="RMSLE", memory=[{"hypothesis": "memory sentinel"}], diagnostics={"feedback sentinel": 0.25},
                  partner_source="partner sentinel")
    parent = {"primary_metric": 0.52, "objective": 0.55}
    names = {"enable_memory": "Experiment memory", "enable_feedback": "Evaluation feedback",
             "enable_planning": "Planning", "enable_complementarity": "Complementary program"}
    for flag, title in names.items():
        full = render_brief(route, parent, ablation=AblationConfig(), **inputs)
        ablated = render_brief(route, parent, ablation=replace(AblationConfig(), **{flag: False}), **inputs)
        assert f"## {title}" in full and f"## {title}" not in ablated
        assert all(f"## {other}" in ablated for other in names.values() if other != title)


@pytest.mark.parametrize(("direction", "mean", "expected"), [("minimize", 0.375, 0.4375), ("maximize", 0.625, 0.5625)])
def test_objective_and_acceptance_in_both_directions(direction, mean, expected):
    parent = {"objective": 0.5}
    candidate = {"mean_metric": mean, "fold_std": 0.25}
    assert objective(candidate, SearchConfig(), direction) == expected
    assert accepts(candidate, parent, SearchConfig(), direction)
    assert not accepts({**candidate, "fold_std": 0.75}, parent, SearchConfig(), direction)
    assert not accepts(candidate, parent, SearchConfig(acceptance_epsilon=0.0625), direction)
    with pytest.raises(ValueError, match="Direction"):
        objective(candidate, SearchConfig(), "ascending")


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
        # The winner has the best primary metric but the most variance. The routing parent has
        # the best variance-adjusted score. The rejected program beats both on the primary metric.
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
