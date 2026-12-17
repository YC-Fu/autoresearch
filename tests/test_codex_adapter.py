"""Unit tests for CodexAgentAdapter, adapter factory, --harness CLI override, and JSONL parsing."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import pytest

from autoresearch.agent_adapter import (
    CodexAgentAdapter,
    PiAgentAdapter,
    ProviderQuotaError,
    RoutingAgentAdapter,
    _extract_codex_error,
    _extract_codex_text,
    _format_exit_detail,
    _parse_codex_usage,
    _write_codex_config,
    classify_provider_error,
    create_agent_adapter,
)
from autoresearch.config import ModelSpec, build_config, load_model_spec
from autoresearch.main import build_parser, config_from_args


def _codex_model(
    *,
    provider: str = "codex",
    model_id: str = "openai/gpt-6.2-sol",
    effort: str = "medium",
    service_tier: str | None = None,
) -> ModelSpec:
    return ModelSpec(
        provider=provider,
        base_url_env="TEST_CODEX_BASE_URL",
        api_key_env="TEST_CODEX_API_KEY",
        model_id=model_id,
        reasoning_effort=effort,
        timeout_s=120,
        max_tokens=32768,
        service_tier=service_tier,
    )


def test_adapter_factory_selection_and_validation():
    pi_model = _codex_model(provider="pi")
    codex_model = _codex_model(provider="codex")

    assert isinstance(create_agent_adapter(pi_model), PiAgentAdapter)
    assert isinstance(create_agent_adapter("PI"), PiAgentAdapter)
    assert isinstance(create_agent_adapter(codex_model), CodexAgentAdapter)
    assert isinstance(create_agent_adapter("codex"), CodexAgentAdapter)

    with pytest.raises(ValueError, match="Unsupported agent provider"):
        create_agent_adapter("unknown")


def test_harness_cli_override_and_yaml_provider_default(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("PRO_LLM_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("PRO_LLM_API_KEY", "sk-test")

    # YAML without explicit provider defaults to "pi"
    bare_yaml = tmp_path / "bare_model.yaml"
    bare_yaml.write_text(
        "base_url_env: PRO_LLM_BASE_URL\n"
        "api_key_env: PRO_LLM_API_KEY\n"
        "model_id: openai/gpt-6.2-sol\n"
        "reasoning_effort: high\n"
        "timeout_s: 600\n",
        encoding="utf-8",
    )
    loaded = load_model_spec(bare_yaml)
    assert loaded.provider == "pi"

    parser = build_parser()
    base_argv = [
        "--task", "pkdd15_taxi",
        "--exp-id", "test-codex",
        "--model", "gpt62_sol_high",
        "--advisor-model", "gpt62_sol_high",
        "--agents", "2",
        "--evaluators", "2",
    ]
    args_default = parser.parse_args(base_argv)
    cfg_default = config_from_args(args_default)
    assert cfg_default.models.main.provider == "pi"
    assert cfg_default.models.advisor is not None
    assert cfg_default.models.advisor.provider == "pi"

    args_codex = parser.parse_args([*base_argv, "--harness", "codex", "--effort", "medium", "--service-tier", "priority"])
    cfg_codex = config_from_args(args_codex)
    assert cfg_codex.models.main.provider == "codex"
    assert cfg_codex.models.main.reasoning_effort == "medium"
    assert cfg_codex.models.main.service_tier == "priority"
    assert cfg_codex.models.advisor is not None
    assert cfg_codex.models.advisor.provider == "codex"
    assert cfg_codex.models.advisor.service_tier == "priority"

    with pytest.raises(ValueError, match="Unsupported harness"):
        build_config(
            task="pkdd15_taxi",
            model="gpt62_sol_high",
            num_agents=1,
            num_evaluators=1,
            harness="invalid",
        )


def test_codex_command_and_config_toml_construction(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("TEST_CODEX_BASE_URL", "https://api.example.invalid/v1")
    monkeypatch.setenv("TEST_CODEX_API_KEY", "sk-secret-do-not-write")

    adapter = CodexAgentAdapter()
    model_with_tier = _codex_model(
        model_id="openai/gpt-6.2-sol",
        effort="high",
        service_tier="priority",
    )
    runtime = model_with_tier.resolve_runtime()
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()

    propose_cmd = adapter.build_propose_command(sandbox, runtime, codex_bin="/usr/bin/codex")
    assert propose_cmd == [
        "/usr/bin/codex",
        "exec",
        "--json",
        "--ephemeral",
        "--skip-git-repo-check",
        "--color",
        "never",
        "--dangerously-bypass-approvals-and-sandbox",
        "-C",
        str(sandbox),
        "-m",
        "openai/gpt-6.2-sol",
        "-c",
        'model_reasoning_effort="high"',
        "-c",
        'service_tier="priority"',
        "-",
    ]

    model_no_tier = _codex_model(model_id="codex/gpt-6.2-sol", effort="medium", service_tier=None)
    plan_cmd = adapter.build_plan_command(tmp_path, model_no_tier.resolve_runtime(), codex_bin="/usr/bin/codex")
    assert "-s" in plan_cmd and "read-only" in plan_cmd
    assert "--dangerously-bypass-approvals-and-sandbox" not in plan_cmd
    assert 'model_reasoning_effort="medium"' in plan_cmd
    assert not any("service_tier" in arg for arg in plan_cmd)
    assert plan_cmd[-1] == "-"

    codex_home = tmp_path / "codex_home"
    codex_home.mkdir()
    inst = codex_home / "instructions.md"
    inst.write_text("System instructions", encoding="utf-8")
    catalog = tmp_path / "codex-models.json"
    catalog.write_text("{}", encoding="utf-8")

    cfg_path = _write_codex_config(codex_home, runtime, model_catalog=catalog, instructions_file=inst)
    raw_toml = cfg_path.read_text(encoding="utf-8")
    assert "sk-secret-do-not-write" not in raw_toml
    parsed = tomllib.loads(raw_toml)
    assert parsed["model_provider"] == "custom"
    assert parsed["model"] == "openai/gpt-6.2-sol"
    assert parsed["model_reasoning_effort"] == "high"
    assert parsed["approval_policy"] == "never"
    assert parsed["service_tier"] == "priority"
    assert parsed["model_catalog_json"] == str(catalog)
    assert parsed["model_instructions_file"] == str(inst)
    assert parsed["model_providers"]["custom"] == {
        "name": "custom",
        "base_url": "https://api.example.invalid/v1",
        "env_key": "AUTORESEARCH_CODEX_API_KEY",
        "wire_api": "responses",
        "requires_openai_auth": False,
    }


def test_codex_jsonl_parsing_text_usage_and_errors():
    # Multi-item session with warning, tool call, two agent messages, and two turns
    stdout = "\n".join([
        json.dumps({"type": "thread.started", "thread_id": "t-1"}),
        json.dumps({
            "type": "item.completed",
            "item": {"id": "item_0", "type": "error", "message": "service tier omitted", "severity": "warning"},
        }),
        json.dumps({"type": "turn.started"}),
        json.dumps({"type": "error", "message": "Reconnecting... 1/5 (stream closed)"}),
        json.dumps({"type": "item.completed", "item": {"id": "item_1", "type": "agent_message", "text": "Working..."}}),
        json.dumps({
            "type": "item.completed",
            "item": {"id": "item_2", "type": "command_execution", "command": "python check_solution.py", "exit_code": 0},
        }),
        json.dumps({"type": "item.completed", "item": {"id": "item_3", "type": "agent_message", "text": '{"ok": true}'}}),
        json.dumps({
            "type": "turn.completed",
            "usage": {"input_tokens": 1200, "cached_input_tokens": 800, "output_tokens": 45, "reasoning_output_tokens": 10},
        }),
        json.dumps({
            "type": "turn.completed",
            "usage": {"input_tokens": 300, "cached_input_tokens": 0, "output_tokens": 15, "cost_usd": 0.0125},
        }),
    ])
    assert _extract_codex_error(stdout) is None
    assert _extract_codex_text(stdout) == '{"ok": true}'
    assert _parse_codex_usage(stdout) == (1500, 60, 0.0125)

    # Hard turn failure extracted
    failed_stdout = "\n".join([
        json.dumps({"type": "thread.started", "thread_id": "t-2"}),
        json.dumps({"type": "turn.started"}),
        json.dumps({"type": "error", "message": "unexpected status 401 Unauthorized: Invalid API key"}),
        json.dumps({"type": "turn.failed", "error": {"message": "401 Unauthorized: Invalid API key"}}),
    ])
    assert _extract_codex_error(failed_stdout) == "401 Unauthorized: Invalid API key"

    # Top-level error without turn.completed extracted
    err_only = "\n".join([
        json.dumps({"type": "thread.started", "thread_id": "t-3"}),
        json.dumps({"type": "error", "message": "HTTP 429 rate limit exceeded"}),
    ])
    assert _extract_codex_error(err_only) == "HTTP 429 rate limit exceeded"

    # Content-list format fallback
    list_msg = json.dumps({
        "type": "item.completed",
        "item": {
            "id": "item_9",
            "type": "message",
            "content": [{"type": "output_text", "text": "line1"}, {"type": "text", "text": "line2"}],
        },
    })
    assert _extract_codex_text(list_msg) == "line1\nline2"


def test_error_classification_quota_vs_retryable_vs_fatal():
    assert classify_provider_error("unexpected status 401 Unauthorized: Invalid API key") == "quota"
    assert classify_provider_error("Error: insufficient_quota on billing account") == "quota"
    assert classify_provider_error("403 Forbidden: account_deactivated") == "quota"

    assert classify_provider_error("HTTP 429 rate_limit_exceeded") == "retryable"
    assert classify_provider_error("503 Service Unavailable: upstream overloaded") == "retryable"
    assert classify_provider_error("upstream stream closed unexpectedly") == "retryable"
    assert classify_provider_error("Reconnecting... 3/5 (connection reset)") == "retryable"

    assert classify_provider_error("Error loading config.toml: invalid syntax") == "fatal"
    assert classify_provider_error("unexpected argument '--bogus'") == "fatal"

    # Combined stderr warning + stdout error preserves both so quota errors are never hidden
    detail = _format_exit_detail('{"type":"error","message":"401 Unauthorized"}', "WARNING: PATH alias skipped")
    assert "WARNING" in detail and "401 Unauthorized" in detail
    assert classify_provider_error(detail) == "quota"


def test_codex_adapter_retry_quota_and_trace_output(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("TEST_CODEX_BASE_URL", "https://api.example.invalid/v1")
    monkeypatch.setenv("TEST_CODEX_API_KEY", "sk-test")
    monkeypatch.setattr("autoresearch.agent_adapter._resolve_codex_bin", lambda _=None: "/usr/bin/codex")

    model = _codex_model(service_tier="priority")
    sandbox = tmp_path / "sb"
    (sandbox / "workspace").mkdir(parents=True)
    (sandbox / "round_brief.md").write_text("# Round 1 brief\n", encoding="utf-8")
    (sandbox / "workspace" / "solution.py").write_text("VALUE = 1\n", encoding="utf-8")

    # 1) Retryable failure resets workspace and succeeds on attempt 2
    calls = {"n": 0}

    def fake_run_retryable(cmd, *, cwd, env, timeout, trace_dir=None, trace_prefix="agent", harness="pi", stdin_text=None):
        calls["n"] += 1
        assert harness == "codex"
        assert stdin_text == "# Round 1 brief\n"
        assert env["AUTORESEARCH_CODEX_API_KEY"] == "sk-test"
        assert env["AUTORESEARCH_NO_FEEDBACK"] == "1"
        if calls["n"] == 1:
            (cwd / "workspace" / "solution.py").write_text("CORRUPTED = 999\n", encoding="utf-8")
            (cwd / "workspace" / "hypothesis.json").write_text("{}", encoding="utf-8")
            raise RuntimeError("codex agent failed with exit code 1: 503 Service Unavailable")
        # Verify workspace was reset before retry
        assert (cwd / "workspace" / "solution.py").read_text(encoding="utf-8") == "VALUE = 1\n"
        assert not (cwd / "workspace" / "hypothesis.json").exists()
        (cwd / "workspace" / "solution.py").write_text("VALUE = 2\n", encoding="utf-8")
        out = "\n".join([
            json.dumps({"type": "item.completed", "item": {"id": "1", "type": "command_execution", "command": "python check_solution.py"}}),
            json.dumps({"type": "turn.completed", "usage": {"input_tokens": 900, "output_tokens": 75}}),
        ])
        return out, ""

    monkeypatch.setattr("autoresearch.agent_adapter._run_isolated", fake_run_retryable)
    trace_dir = tmp_path / "trace_propose"
    adapter = CodexAgentAdapter(max_retries=2, retry_delay_s=0.0)
    res = adapter.propose(
        sandbox,
        model,
        round_id=7,
        trace_dir=trace_dir,
        sandbox_threads=3,
        extra_env={"AUTORESEARCH_NO_FEEDBACK": "1"},
    )
    assert calls["n"] == 2
    assert res.input_tokens == 900
    assert res.output_tokens == 75
    assert res.simulated is False
    meta = json.loads((trace_dir / "agent_meta.json").read_text(encoding="utf-8"))
    assert meta["provider"] == "codex"
    assert meta["attempts"] == 2
    assert meta["service_tier"] == "priority"
    assert meta["used_check_solution"] is True

    # 2) Quota error aborts immediately without retrying
    quota_calls = {"n": 0}

    def fake_run_quota(cmd, *, cwd, env, timeout, trace_dir=None, trace_prefix="agent", harness="pi", stdin_text=None):
        quota_calls["n"] += 1
        raise RuntimeError("codex agent failed with exit code 1: WARNING: x\n401 Unauthorized")

    monkeypatch.setattr("autoresearch.agent_adapter._run_isolated", fake_run_quota)
    with pytest.raises(ProviderQuotaError):
        adapter.propose(sandbox, model, round_id=8)
    assert quota_calls["n"] == 1

    # 3) plan() passes system prompt via instructions file and records advisor traces
    def fake_run_plan(cmd, *, cwd, env, timeout, trace_dir=None, trace_prefix="agent", harness="pi", stdin_text=None):
        assert trace_prefix == "advisor"
        assert stdin_text == "Plan prompt"
        cfg = tomllib.loads((Path(env["CODEX_HOME"]) / "config.toml").read_text(encoding="utf-8"))
        assert Path(cfg["model_instructions_file"]).read_text(encoding="utf-8") == "System advisor prompt"
        out = "\n".join([
            json.dumps({"type": "item.completed", "item": {"id": "m1", "type": "agent_message", "text": '{"assessment": "ok"}'}}),
            json.dumps({"type": "turn.completed", "usage": {"input_tokens": 410, "output_tokens": 22}}),
        ])
        return out, ""

    monkeypatch.setattr("autoresearch.agent_adapter._run_isolated", fake_run_plan)
    plan_trace = tmp_path / "trace_plan"
    plan_res = adapter.plan("Plan prompt", model, system_prompt="System advisor prompt", trace_dir=plan_trace)
    assert plan_res.text == '{"assessment": "ok"}'
    assert plan_res.input_tokens == 410
    assert plan_res.output_tokens == 22
    assert (plan_trace / "advisor_response.txt").read_text(encoding="utf-8") == '{"assessment": "ok"}'
    advisor_meta = json.loads((plan_trace / "advisor_meta.json").read_text(encoding="utf-8"))
    assert advisor_meta["provider"] == "codex"
    assert advisor_meta["input_tokens"] == 410


def test_routing_adapter_dispatches_by_model_provider(monkeypatch):
    monkeypatch.setenv("TEST_CODEX_BASE_URL", "https://api.example.invalid/v1")
    monkeypatch.setenv("TEST_CODEX_API_KEY", "sk-test")
    monkeypatch.setattr("autoresearch.agent_adapter._resolve_codex_bin", lambda _=None: "/usr/bin/codex")

    router = RoutingAgentAdapter()
    pi_model = _codex_model(provider="pi")
    codex_model = _codex_model(provider="codex")
    router.validate_endpoint(pi_model)
    router.validate_endpoint(codex_model)
    assert isinstance(router._for(pi_model), PiAgentAdapter)
    assert isinstance(router._for(codex_model), CodexAgentAdapter)


def test_run_campaign_auto_selects_codex_adapter_and_records_manifest(tmp_path: Path, monkeypatch):
    from autoresearch.agent_adapter import PlanCallResult, ProposalResult
    from autoresearch.main import run_campaign
    from autoresearch.task import load_task

    monkeypatch.setenv("PRO_LLM_BASE_URL", "https://api.example.invalid/v1")
    monkeypatch.setenv("PRO_LLM_API_KEY", "sk-test")
    monkeypatch.setattr("autoresearch.agent_adapter._resolve_codex_bin", lambda _=None: "/usr/bin/codex")

    prepared = tmp_path / "prepared"
    sample = tmp_path / "sample"
    prepared.mkdir()
    sample.mkdir()
    (prepared / "stub.bin").write_bytes(b"prepared")
    (sample / "stub.bin").write_bytes(b"sample")

    created: list[object] = []
    orig_create = create_agent_adapter

    def spy_create(model_or_provider, **kwargs):
        adapter = orig_create(model_or_provider, **kwargs)
        created.append(adapter)
        return adapter

    monkeypatch.setattr("autoresearch.main.create_agent_adapter", spy_create)

    def fake_propose(self, sandbox, model, *, round_id, trace_dir=None, sandbox_threads=2, extra_env=None):
        (sandbox / "workspace" / "solution.py").write_text("# modified\n", encoding="utf-8")
        (sandbox / "workspace" / "hypothesis.json").write_text(
            json.dumps({
                "hypothesis": "Stub change",
                "rationale": "Test manifest harness",
                "axis": "model",
                "expected_slice_impact": "None",
                "changes": ["Stub edit"],
            }),
            encoding="utf-8",
        )
        return ProposalResult(100, 20, 0.0, False)

    def fake_plan(self, prompt, model, *, system_prompt, trace_dir=None):
        payload = {
            "assessment": "ok",
            "global_lessons": [],
            "retire_branches": [],
            "branches": [{"name": "b1", "family": "lightgbm", "priority": 2, "strategy": "Stub"}],
        }
        return PlanCallResult(json.dumps(payload), 50, 10, 0.0, False)

    monkeypatch.setattr(CodexAgentAdapter, "propose", fake_propose)
    monkeypatch.setattr(CodexAgentAdapter, "plan", fake_plan)

    real_task = load_task("prudential_life")

    class _StubTask:
        name = real_task.name
        metric_name = real_task.metric_name
        direction = real_task.direction
        hashes = real_task.hashes
        baseline_solution_path = real_task.baseline_solution_path
        program_md_path = real_task.program_md_path
        check_script_path = None

        def metadata(self):
            return real_task.metadata()

        def verify_integrity(self):
            return None

        def load_validation(self, _prepared):
            return None

        def smoke_test(self, *_args, **_kwargs):
            return None

        def evaluate(self, _solution, _data, out_dir, **_kwargs):
            out_dir.mkdir(parents=True, exist_ok=True)
            diag = out_dir / "diagnostics.json"
            diag.write_text(json.dumps({"primary_metric": 0.60, "fold_metrics": [0.60] * 5}), encoding="utf-8")
            return {
                "status": "evaluated",
                "primary_metric": 0.60,
                "mean_metric": 0.60,
                "fold_std": 0.01,
                "overfit_gap": 0.01,
                "duration_s": 0.1,
                "diagnostics_path": str(diag),
            }

    monkeypatch.setattr("autoresearch.main.load_task", lambda *_a, **_kw: _StubTask())
    monkeypatch.setattr(
        "autoresearch.main.generate_eda_report",
        lambda _task, _data, _stats, path, **_kw: path.write_text("# Stub EDA\n", encoding="utf-8"),
    )

    cfg = build_config(
        task="prudential_life",
        model="gpt62_sol_high",
        num_agents=1,
        num_evaluators=1,
        max_evaluations=1,
        effort="medium",
        harness="codex",
        timeout_s=30,
        evaluator_threads=2,
        sandbox_threads=2,
        prepared_dir=str(prepared),
        sample_dir=str(sample),
    )
    run_dir = tmp_path / "run_codex_manifest"
    summary = run_campaign(cfg, run_dir)

    assert len(created) == 1 and isinstance(created[0], CodexAgentAdapter)
    assert summary["completed"] == 1
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["config"]["models"]["main"]["provider"] == "codex"


