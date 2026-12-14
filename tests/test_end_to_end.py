"""End-to-end v5 campaign tests: full mode, all 3 ablations, final_test, and analyze."""

from __future__ import annotations

from pathlib import Path

import pytest

from autoresearch.agent_adapter import MockAgentAdapter
from autoresearch.config import AblationConfig, ModelSpec, build_config
from autoresearch.db import Store
from autoresearch.main import run_campaign
from autoresearch.task import load_task
from scripts.analyze import analyze
from scripts.final_test import final_test
from tasks.prudential_life.prepare_data import prepare as prepare_prudential


@pytest.fixture(scope="module")
def e2e_data(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("e2e_v5")
    prepared = root / "prepared"
    sample = root / "sample"
    private = root / "private_test"
    prepare_prudential(root / "raw", prepared, sample, private, synthetic=True)
    return {"root": root, "prepared": prepared, "sample": sample, "private": private}


def _mock_model() -> ModelSpec:
    return ModelSpec(
        provider="mock",
        base_url_env="MOCK_BASE_URL",
        api_key_env="MOCK_API_KEY",
        model_id="mock-model",
        reasoning_effort="medium",
        timeout_s=60,
    )


def _make_cfg(e2e_data: dict[str, Path], *, ablation: AblationConfig | None = None):
    return build_config(
        task="prudential_life",
        model=_mock_model(),
        num_agents=2,
        num_evaluators=2,
        max_evaluations=5,
        milestone_every=3,
        timeout_s=30,
        evaluator_threads=2,
        sandbox_threads=2,
        ablation=ablation,
        prepared_dir=str(e2e_data["prepared"]),
        sample_dir=str(e2e_data["sample"]),
    )


def test_e2e_full_and_three_ablations(e2e_data: dict[str, Path], tmp_path: Path):
    task = load_task("prudential_life")
    adapter = MockAgentAdapter(task.mock_proposal)

    # 1. Full mode
    run_full = tmp_path / "full"
    run_campaign(_make_cfg(e2e_data), run_full, adapter=adapter)
    assert (run_full / "eda_report.md").is_file()
    store_full = Store(run_full / "state.db")
    assert store_full.completed() == 5
    # Low-frequency advisor: opening + at most 1-2 milestones/confluence
    assert 1 <= len(store_full.advisories()) <= 3
    assert len(store_full.all_ledger_entries()) == 5

    # 2. --no-planning: 0 advisor calls, deterministic 3 tracks
    run_np = tmp_path / "no-plan"
    run_campaign(_make_cfg(e2e_data, ablation=AblationConfig(enable_planning=False)), run_np, adapter=adapter)
    store_np = Store(run_np / "state.db")
    assert store_np.completed() == 5
    assert all(a["model_id"] == "deterministic" and a["input_tokens"] == 0 for a in store_np.advisories())
    assert {str(b["name"]) for b in store_np.branches()} == {"track-1", "track-2", "track-3"}

    # 3. --no-memory
    run_nm = tmp_path / "no-mem"
    run_campaign(_make_cfg(e2e_data, ablation=AblationConfig(enable_memory=False)), run_nm, adapter=adapter)
    assert Store(run_nm / "state.db").completed() == 5

    # 4. --no-feedback: EDA strips baseline error slices section
    run_nf = tmp_path / "no-fb"
    run_campaign(_make_cfg(e2e_data, ablation=AblationConfig(enable_feedback=False)), run_nf, adapter=adapter)
    assert Store(run_nf / "state.db").completed() == 5
    assert "Baseline High-Weight Error Slice Profile" not in (run_nf / "eda_report.md").read_text()

    # 5. Final test (single & ensemble) + analyze
    res_single = final_test(run_full, None, e2e_data["private"], ensemble=False)
    assert "primary_metric" in res_single
    res_ens = final_test(run_full, None, e2e_data["private"], ensemble=True)
    assert "primary_metric" in res_ens

    out_dir = analyze([run_full, run_np])
    assert (out_dir / "best_metric.png").is_file()
    assert (out_dir / "branch_evolution.png").is_file()
    assert (out_dir / "model_cost.png").is_file()
    assert (out_dir / "ablation_comparison.png").is_file()
    assert (out_dir / "summary.md").is_file()
