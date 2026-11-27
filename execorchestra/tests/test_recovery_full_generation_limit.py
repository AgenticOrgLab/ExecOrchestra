"""Exercise the full-generation limit through the recovery controller."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from sgar_mvp.src.executable_plan import (
    CompilePurpose,
    ExecutablePlan,
    ExecutablePlanStep,
    PlanCompilationFailure,
    PlanObjectiveEvidence,
    PlanRevisionRef,
    ResourceUsageRecord,
    SealedPlanCompilationArtifact,
    StepOutputContract,
    StepOutputRef,
)
from sgar_mvp.src.executors import ExecutionResult
from sgar_mvp.src.pipeline_control import SubtaskRevisionRef, canonical_sha256
from sgar_mvp.src.recovery_control import RecoveryEventLedger, RecoveryPolicy
from sgar_mvp.src.recovery_controller import RecoveryController
from sgar_mvp.src.resource_runtime import ResourceCallResult, ResourceCallStatus
from sgar_mvp.src.schema import OperationKind


RUN_ID = "recovery-limit-test"
MODEL_ID = "model.test.v1"
REVISION = SubtaskRevisionRef(graph_revision=0, subtask_id="task_1", subtask_revision=0)
PLAN_HASHES = {
    "contract_sha256": canonical_sha256("contract"),
    "candidate_pool_sha256": canonical_sha256("candidate-pool"),
    "retrieval_evidence_sha256": canonical_sha256("retrieval"),
    "compiler_input_sha256": canonical_sha256("compiler-input"),
}


def _compiled_artifact(plan_revision, *, fails=False):
    revision = PlanRevisionRef(
        subtask_revision=REVISION,
        plan_revision=plan_revision,
        compile_purpose=CompilePurpose.EXECUTION_ADAPTATION if plan_revision else CompilePurpose.INITIAL,
    )
    common = dict(
        run_id=RUN_ID,
        plan_revision=revision,
        pricing_catalog_sha256=canonical_sha256("pricing"),
        prompt_sha256=canonical_sha256("prompt"),
        compiler_model_resource_id=MODEL_ID,
        compiler_model_api_id="test-model",
        **PLAN_HASHES,
    )
    if fails:
        return SealedPlanCompilationArtifact(
            **common,
            status="failed",
            failure=PlanCompilationFailure(
                responsibility="research",
                failure_stage="plan_compilation",
                failure_code="compiler_plan_invalid",
                failure_layer="selection",
                message_sha256=canonical_sha256("compiler plan invalid"),
            ),
        )

    step = ExecutablePlanStep(
        step_id="produce",
        resource_id=MODEL_ID,
        capability_operation_id="generate",
        resource_type="model",
        operation_kind=OperationKind.PRODUCE_ARTIFACT,
        intent="Produce the answer.",
        output_key="answer",
        expected_output_contract=StepOutputContract(artifact_type="plaintext"),
    )
    plan = ExecutablePlan(
        plan_revision=revision,
        **PLAN_HASHES,
        selected_resource_ids=(MODEL_ID,),
        resource_usage=(ResourceUsageRecord(
            resource_id=MODEL_ID, use_as="executable_step", attached_to_steps=(step.step_id,),
        ),),
        steps=(step,),
        final_output=StepOutputRef(step_id=step.step_id, output_key=step.output_key),
        execution_strategy="model_assisted",
        objective_evidence=PlanObjectiveEvidence(
            contract_satisfied=True,
            dependency_complete=True,
            runtime_compatible=True,
            final_output_reachable=True,
            selected_resource_count=1,
            executable_step_count=1,
            cost_comparison_status="comparable",
            objective_status="valid",
        ),
    )
    lowering_hash = canonical_sha256({"test_lowering": plan.plan_sha256})
    return SealedPlanCompilationArtifact(
        **common,
        status="success",
        executable_plan=plan,
        compiler_response_sha256=canonical_sha256("response"),
        compiler_draft_sha256=canonical_sha256("draft"),
        validation_audit={"validated_plan_sha256": plan.plan_sha256},
        lowered_plan={"lowering_sha256": lowering_hash},
        lowering_audit={"plan_sha256": plan.plan_sha256},
        lowered_plan_semantic_sha256=plan.plan_sha256,
        lowering_sha256=lowering_hash,
    )


@pytest.fixture
def run_recovery(tmp_path):
    def run(*, limit, initial_failure=False, success_revision=None, mode="legacy_extended", has_fallback=True):
        initial = _compiled_artifact(0, fails=initial_failure)
        compilation = SimpleNamespace(
            compile_initial=AsyncMock(return_value=initial),
            adapt=AsyncMock(side_effect=lambda **args: _compiled_artifact(args["plan_revision"])),
        )

        def execute(*, artifact, **_kwargs):
            if artifact.plan_revision.plan_revision == success_revision:
                return ExecutionResult(is_success=True, output_data="answer")
            return ExecutionResult(
                is_success=False,
                output_data="",
                error_log="Provider returned a server error.",
                cost_metric={"failure": {
                    "responsibility": "infrastructure",
                    "failure_stage": "downstream_model_transport",
                    "failure_code": "provider_server_error",
                    "response_received": False,
                }},
            )

        execution = SimpleNamespace(execute=AsyncMock(side_effect=execute))
        fallback = SimpleNamespace(generate=AsyncMock(return_value=ResourceCallResult(
            call_id="fallback",
            resource_id=MODEL_ID,
            entrypoint_id="invoke",
            status=ResourceCallStatus.SUCCESS,
            presentation="diagnostic answer",
        ))) if has_fallback else None
        policy = RecoveryPolicy(
            sealed_runtime_mode=mode,
            max_full_generation_calls=limit,
            full_generation_model_resource_id=MODEL_ID,
        )
        ledger = RecoveryEventLedger(output_dir=tmp_path, run_id=RUN_ID)
        controller = RecoveryController(
            run_id=RUN_ID,
            policy=policy,
            ledger=ledger,
            compilation_port=compilation,
            execution_port=execution,
            full_generation_port=fallback,
        )
        snapshot = SimpleNamespace(revision=REVISION, candidate_pool_sha256=PLAN_HASHES["candidate_pool_sha256"])
        terminal = asyncio.run(controller.execute_subtask(
            subtask=SimpleNamespace(id=REVISION.subtask_id),
            routing_session=SimpleNamespace(candidate_pool_snapshot=snapshot),
            frozen_candidate_pool=SimpleNamespace(candidate_pool_snapshot=snapshot),
            compiler_context=None,
            resource_definitions={},
            runtime_capabilities=None,
            pricing_catalog=None,
        ))
        events = [json.loads(line) for line in ledger.events_path.read_text(encoding="utf-8").splitlines()]
        return terminal, compilation, execution, fallback, events

    return run


@pytest.mark.parametrize("initial_failure", [True, False], ids=["initial-compile-failure", "adaptations-exhausted"])
@pytest.mark.parametrize(
    ("mode", "limit", "fallback_calls"),
    [
        ("legacy_extended", 0, 0),
        ("legacy_extended", 1, 1),
        ("strict_plan_only", 1, 0),
    ],
)
def test_recovery_respects_full_generation_limit(run_recovery, initial_failure, mode, limit, fallback_calls):
    terminal, compilation, execution, fallback, events = run_recovery(
        limit=limit, mode=mode, initial_failure=initial_failure,
    )
    assert terminal.adaptation_attempts == (0 if initial_failure else 2)
    assert compilation.adapt.await_count == terminal.adaptation_attempts
    assert execution.execute.await_count == (0 if initial_failure else 3)
    assert fallback.generate.await_count == fallback_calls
    assert terminal.full_generation_attempts == fallback_calls
    assert terminal.operation_ref.full_generation_count == fallback_calls
    assert events[-1]["event_type"] == "recovery_terminal"
    assert events[-1]["full_generation_attempts"] == fallback_calls
    for event_type in ("full_generation_started", "full_generation_finished"):
        assert sum(event["event_type"] == event_type for event in events) == fallback_calls
    original_code = "compiler_plan_invalid" if initial_failure else "provider_server_error"
    assert terminal.primary_failure.failure_code == original_code
    if initial_failure:
        decision, = [event["decision"] for event in events if event["event_type"] == "recovery_decision"]
        assert decision == ("full_generation" if fallback_calls else "terminal")
    if not fallback_calls:
        assert terminal.status == ("research_failure" if initial_failure else "infrastructure_failure")
        assert terminal.terminal_failure.failure_code == original_code


@pytest.mark.parametrize("success_revision", [0, 1], ids=["initial-plan-success", "adaptation-success"])
def test_legacy_recovery_can_execute_plans_without_a_fallback_port(run_recovery, success_revision):
    terminal, _, execution, _, _ = run_recovery(
        limit=0, success_revision=success_revision, has_fallback=False,
    )
    assert terminal.status == "evaluating"
    assert terminal.execution_result.output_data == "answer"
    assert terminal.adaptation_attempts == success_revision
    assert execution.execute.await_count == success_revision + 1
    assert terminal.full_generation_attempts == 0
