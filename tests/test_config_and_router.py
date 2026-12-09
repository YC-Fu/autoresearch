from dataclasses import replace

import pytest

from autoresearch.agent_adapter import PiAgentAdapter
from autoresearch.config import ROOT, AblationConfig, SearchConfig, load_config
from autoresearch.router import Route, accepts, model_route, render_brief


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


def test_ablation_removes_blocks_and_acceptance_penalizes_variance():
    route = Route(0, 0, 1, 2, "strong", "crossover")
    inputs = dict(memory=[{"hypothesis": "memory sentinel"}], diagnostics={"feedback sentinel": 0.25},
                  partner_source="partner sentinel")
    parent = {"val_rmsle": 0.52, "objective": 0.55}
    names = {"enable_memory": "Experiment memory", "enable_feedback": "Evaluation feedback",
             "enable_planning": "Planning", "enable_complementarity": "Complementary program"}
    for flag, title in names.items():
        full = render_brief(route, parent, ablation=AblationConfig(), **inputs)
        ablated = render_brief(route, parent, ablation=replace(AblationConfig(), **{flag: False}), **inputs)
        assert f"## {title}" in full and f"## {title}" not in ablated
        assert all(f"## {other}" in ablated for other in names.values() if other != title)
    assert accepts({"mean_rmsle": 0.50, "fold_std": 0.10}, parent, SearchConfig())
    assert not accepts({"mean_rmsle": 0.50, "fold_std": 0.30}, parent, SearchConfig())
    assert not accepts({"mean_rmsle": 0.53, "fold_std": 0.0}, parent, SearchConfig(acceptance_epsilon=0.05))
