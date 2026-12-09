"""Exercise pipeline argument forwarding without paid work or containers."""

import asyncio
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from evaluation.gaia import check_manifest_identity, run_validation
from scripts import run_apptainer
from sgar_mvp import main
from sgar_mvp.scripts import external_substrate_worker
from sgar_mvp.src import apptainer_runtime, external_runtime_contract, external_worker_runtime
from sgar_mvp.src.embedding_runtime import (
    EmbeddingRequestLimitError,
    authorize_embedding_request,
)
from sgar_mvp.src.model_accounting import ModelCallContext
from sgar_mvp.src.runtime_abstraction import (
    RuntimeInjectionError,
    require_legacy_runtime,
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


class ReadyRuntime:
    image_sha256 = "1" * 64

    def __init__(self, **kwargs):
        self.ready_checks = 0
        self.records = []

    def require_pipeline_ready(self):
        self.ready_checks += 1

    async def execute(self, **kwargs):
        pytest.fail("Unexpected external execution")


@pytest.fixture
def pipeline(monkeypatch):
    config = {"llm_key": "fake-key-for-pipeline-tests"}
    observed = SimpleNamespace(
        config=config,
        calls=[],
        result=main.PipelineTerminalStatus("success_with_warnings"),
        pause=False,
        probe_zero_limits=False,
    )
    monkeypatch.setattr(main, "load_config", lambda *args, **kwargs: config)
    monkeypatch.setattr(os, "environ", os.environ.copy())

    async def execute(config, query, directory, report, ledger, *args, **options):
        output = Path(directory)
        observed.calls.append(
            SimpleNamespace(
                config=config,
                query=query,
                output=output,
                report=Path(report),
                run_id=ledger.run_id,
                generation_limit=ledger.max_generation_requests,
                deadline=read_json(output / "model_request_budget.json")["deadline_monotonic"],
                **options,
            )
        )
        if options["execution_substrate"] is not None:
            assert options["execution_substrate"].ready_checks > 0
            with pytest.raises(RuntimeInjectionError, match="UNBOUND_RUNTIME_PATH"):
                require_legacy_runtime("test")
        if observed.pause:
            await asyncio.Future()
        if observed.probe_zero_limits:
            with pytest.raises(EmbeddingRequestLimitError):
                authorize_embedding_request(model_id="unit-test", input_count=1)
            ledger.start_call(
                context=ModelCallContext(stage="planner_decompose"),
                model_ref="unit-test",
                request_sha256="1" * 64,
            )
            pytest.fail("The generation request crossed the zero limit")
        if str(observed.result) in {"complete_success", "success_with_warnings"}:
            (output / "final_output.txt").write_text("42", encoding="utf-8")
        audit = options["system_role_probe_audit"]
        audit.bind_git_runtime(applied_ready_state_sha256="1" * 64)
        audit.mark_verified()
        return observed.result

    monkeypatch.setattr(main, "_run_pipeline_with_cost_ledger", execute)
    return observed


def test_legacy_positional_arguments_and_return_value(tmp_path, pipeline):
    config, diagnostics, prepared = {}, {}, object()
    runtime = ReadyRuntime()
    report = tmp_path / "report.md"
    result = asyncio.run(main.run_pipeline(
        config, "Keep the query", str(tmp_path), str(report),
        diagnostics, prepared, "declared", "legacy-run", "baseline", "git",
        execution_substrate=runtime,
        execution_substrate_mode="external",
        max_generation_requests=5,
        max_embedding_requests=3,
        require_final_delivery=False,
        method_deadline_monotonic=123.5,
    ))
    (call,) = pipeline.calls
    assert result is pipeline.result
    assert (call.query, call.output, call.report, call.run_id) == (
        "Keep the query", tmp_path, report, "legacy-run",
    )
    assert call.config is config
    assert call.query_diagnostics is diagnostics
    assert call.task_invocation is prepared
    assert (call.network_policy_mode, call.planner_variant, call.runtime_authority) == (
        "declared", "baseline", "git",
    )
    assert call.execution_substrate is runtime
    assert runtime.ready_checks == 1
    assert call.require_final_delivery is False
    assert (call.generation_limit, call.deadline) == (5, 123.5)
    assert read_json(tmp_path / "embedding_summary.json")["max_embedding_requests"] == 3
    require_legacy_runtime("after the run")


def test_zero_limits_block_before_requests(tmp_path, pipeline):
    pipeline.probe_zero_limits = True
    result = asyncio.run(main.run_pipeline(
        {}, "Test limits", str(tmp_path), str(tmp_path / "report.md"),
        max_generation_requests=0, max_embedding_requests=0,
    ))
    assert result == "structured_failure"
    assert result.failure.failure_code == "generation_request_limit_reached"
    embedding = read_json(tmp_path / "embedding_summary.json")
    assert embedding["max_embedding_requests"] == embedding["started_request_count"] == 0
    assert embedding["blocked_request_count"] == 1
    assert read_json(tmp_path / "cost_summary.json")["started_call_count"] == 0


def test_external_mode_requires_ready_substrate(tmp_path, pipeline):
    with pytest.raises(RuntimeInjectionError, match="requires an execution substrate"):
        asyncio.run(main.run_pipeline(
            {}, "External", str(tmp_path), str(tmp_path / "report.md"),
            execution_substrate_mode="external",
        ))
    assert not pipeline.calls
    assert not (tmp_path / "model_request_budget.json").exists()


@pytest.mark.parametrize("generation_limit, deadline_sec", [(None, None), (7, 30)])
def test_cli_invocation(monkeypatch, tmp_path, pipeline, generation_limit, deadline_sec):
    monkeypatch.setattr(main, "time", SimpleNamespace(monotonic=lambda: 100.0))
    monkeypatch.setattr(main.logger, "add", lambda *args, **kwargs: None)
    monkeypatch.setattr(main.terminal_progress, "configure", lambda **kwargs: None)
    monkeypatch.setattr(main, "_git_checkout_runtime_identity", lambda path: {"tracked_dirty": False})
    monkeypatch.setattr(main, "validate_formal_secret_config", lambda config: SimpleNamespace(
        protocol="unit-test", policy_sha256="1" * 64,
    ))
    monkeypatch.setattr(main, "build_retrieval_runtime_identity", lambda **kwargs: SimpleNamespace(
        identity_sha256="2" * 64,
    ))
    monkeypatch.setattr(main, "load_applied_model_ready_state", lambda *args, **kwargs: SimpleNamespace(
        health_sha256="3" * 64, models=[],
    ))
    index_manifest = Path(main.PROJECT_ROOT) / "Pool/index_meta/index_build_manifest.json"
    read_text = Path.read_text

    def read_with_index(path, *args, **kwargs):
        if path == index_manifest:
            return '{"generation_id":"test-generation"}'
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_with_index)
    run_dir = tmp_path / "cli"
    argv = ["sgar", "--query", "Answer the question", "--run-dir", str(run_dir)]
    if generation_limit is not None:
        pipeline.config["runtime_settings"] = {"runtime_authority": "release"}
        argv += [
            "--max-generation-requests", str(generation_limit),
            "--deadline-sec", str(deadline_sec),
            "--network-policy", "declared", "--planner-variant", "baseline",
            "--runtime-authority", "git",
        ]
    monkeypatch.setattr(sys, "argv", argv)
    assert main.main() == 0
    (call,) = pipeline.calls
    assert call.task_invocation.invocation.query == "Answer the question"
    assert call.output == run_dir
    assert call.report == run_dir / "experiment_report.md"
    assert call.generation_limit == generation_limit
    assert call.deadline == (None if deadline_sec is None else 100.0 + deadline_sec)
    assert call.network_policy_mode == ("disabled" if generation_limit is None else "declared")
    assert call.planner_variant == ("resource_aware" if generation_limit is None else "baseline")
    assert call.runtime_authority == "git"
    assert read_json(run_dir / "run_manifest.json")["status"] == "succeeded"
    assert read_json(run_dir / "embedding_summary.json")["max_embedding_requests"] is None


@pytest.mark.parametrize("timed_out", [False, True])
def test_gaia_keeps_manifest_budgets_and_outer_timeout(monkeypatch, tmp_path, pipeline, timed_out):
    pipeline.pause = timed_out
    dataset = tmp_path / "dataset"
    views = dataset / "views"
    views.mkdir(parents=True)
    (dataset / "dataset_manifest.json").write_text('{"task_count":165,"immutable":true}')
    rows = (
        ("agent_visible", {"Question": "Return 42", "Level": 1}),
        ("evaluator_only", {"Final answer": "42"}),
    )
    for name, row in rows:
        (views / f"{name}.jsonl").write_text(
            "".join(json.dumps(dict(row, task_id=str(i))) + "\n" for i in range(165)),
            encoding="utf-8",
        )
    manifest_path = tmp_path / "manifest.json"
    generation_limit, embedding_limit = (7, 3) if timed_out else (None, None)
    manifest_path.write_text(json.dumps({
        "status": "FROZEN",
        "freeze_gate": {"passed": True},
        "method_id": "unit-test",
        "manifest_sha256": "1" * 64,
        "resources": {"effective_pool_sha256": "2" * 64},
        "budget": {
            "max_generation_requests_per_task": generation_limit,
            "max_embedding_requests_per_task": embedding_limit,
        },
    }), encoding="utf-8")
    monkeypatch.setattr(check_manifest_identity, "check_identity", lambda *args: {
        "ready_for_exact_manifest_run": True,
        "mismatches": [],
        "checks": {"resources.effective_pool_sha256": {"current": "2" * 64}},
    })
    monkeypatch.setattr(sys, "path", sys.path.copy())
    result = asyncio.run(run_validation.run_validation(
        dataset, Path(main.PROJECT_ROOT), manifest_path, tmp_path / "runs",
        task_ids={"0"}, task_timeout_sec=0.05 if timed_out else None,
    ))
    (call,) = pipeline.calls
    (trial,) = result["results"]
    assert call.run_id == "gaia-v1-0"
    assert call.task_invocation.invocation.query == "Return 42"
    assert call.generation_limit == generation_limit
    assert call.deadline is None
    assert call.network_policy_mode == "disabled"
    assert trial["status"] == ("task_timeout" if timed_out else "success_with_warnings")
    assert trial["score"] == (0.0 if timed_out else 1.0)
    assert read_json(call.output / "embedding_summary.json")["max_embedding_requests"] == embedding_limit
    assert (call.output / "cost_summary.json").is_file()


@pytest.mark.parametrize("mode, deadline_sec", [
    (None, None), ("pipeline", None), ("pipeline", 0), ("pipeline", 20),
])
def test_apptainer_entry_point(monkeypatch, tmp_path, pipeline, mode, deadline_sec):
    monkeypatch.setattr(apptainer_runtime, "ApptainerExecutionSubstrate", ReadyRuntime)
    monkeypatch.setattr(run_apptainer, "time", SimpleNamespace(monotonic=lambda: 100.0))

    async def verify_contract(runtime, path):
        assert runtime.ready_checks == 1
        assert Path(path) == tmp_path / "contract"
        return {"passed": True}

    monkeypatch.setattr(external_runtime_contract, "verify_production_contract", verify_contract)
    argv = [
        "run_apptainer", "--image", "test.sif",
        "--image-sha256", ReadyRuntime.image_sha256, "--output-dir", str(tmp_path),
        "--run-id", "apptainer-run", "--apptainer", "apptainer", "--tools-prefix", "tools",
        "--query", "Return 42",
    ]
    if mode is not None:
        argv += ["--mode", mode]
    if deadline_sec is not None:
        argv += ["--deadline-sec", str(deadline_sec), "--max-generation-requests", "5"]
    monkeypatch.setattr(sys, "argv", argv)
    run_apptainer.main()
    result = read_json(tmp_path / "apptainer-result.json")
    assert result["passed"]
    if mode is None:
        assert result["classification"] == "APPTAINER_RESOURCE_AND_ARTIFACT_CONTRACT_ONLY"
        assert not pipeline.calls
        return

    (call,) = pipeline.calls
    assert call.execution_substrate_mode == "external"
    assert call.execution_substrate.ready_checks == 2
    assert call.require_final_delivery is True
    assert call.network_policy_mode == "disabled"
    assert call.generation_limit == (5 if deadline_sec is not None else None)
    assert call.deadline == (100.0 + deadline_sec if deadline_sec else None)
    assert read_json(call.output / "embedding_summary.json")["max_embedding_requests"] is None
    assert result["pipeline_status"] == "success_with_warnings"


@pytest.mark.parametrize("scenario", ["default", "explicit_options", "not_ready"])
def test_external_worker_terminal_protocol(monkeypatch, tmp_path, pipeline, capsys, scenario):
    monkeypatch.setattr(external_worker_runtime, "JsonLinesExecutionSubstrate", ReadyRuntime)
    explicit_options = scenario == "explicit_options"
    not_ready = scenario == "not_ready"
    if not_ready:
        def reject_runtime(self):
            raise RuntimeInjectionError("runtime not ready")

        def reject_loading_config(*args, **kwargs):
            pytest.fail("Worker loaded configuration before checking runtime readiness")

        monkeypatch.setattr(ReadyRuntime, "require_pipeline_ready", reject_runtime)
        monkeypatch.setattr(main, "load_config", reject_loading_config)
    argv = [
        "external_substrate_worker", "--config", "config.json", "--query", "Return 42",
        "--output-dir", str(tmp_path), "--report-path", str(tmp_path / "report.md"),
        "--run-id", "worker-run", "--trial-id", "trial",
    ]
    if explicit_options:
        argv += [
            "--max-generation-requests", "7", "--max-embedding-requests", "3",
            "--method-deadline-monotonic", "19.5", "--allow-missing-delivery",
        ]
    monkeypatch.setattr(sys, "argv", argv)
    with monkeypatch.context() as worker:
        worker.setattr(sys, "stdout", sys.stdout)
        assert external_substrate_worker.main() == (1 if not_ready else 0)
    terminal = read_json(tmp_path / "worker_terminal.json")
    assert json.loads(capsys.readouterr().out) == terminal
    assert terminal["protocol"] == "sgar-external-substrate-terminal-v1"
    if not_ready:
        assert not pipeline.calls
        assert terminal["status"] == "error"
        assert terminal["result"]["error_type"] == "RuntimeInjectionError"
        return

    (call,) = pipeline.calls
    assert call.execution_substrate_mode == "external"
    assert call.execution_substrate.ready_checks == 2
    assert call.require_final_delivery is (not explicit_options)
    assert call.network_policy_mode == "disabled"
    assert call.generation_limit == (7 if explicit_options else None)
    assert call.deadline == (19.5 if explicit_options else None)
    embedding = read_json(call.output / "embedding_summary.json")
    assert embedding["max_embedding_requests"] == (3 if explicit_options else None)
    assert terminal["status"] == "completed"
    assert terminal["result"]["pipeline_status"] == "success_with_warnings"
