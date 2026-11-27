"""Cover the evaluator scope policy and its execution-validation entry point."""

import asyncio
import sys
from unittest.mock import AsyncMock

import pytest

from sgar_mvp.src.executors import ExecutionResult
from sgar_mvp.src.model_transport import AsyncModelTransportPort, ProviderEndpointIdentity
from sgar_mvp.src.orchestrator import DAGOrchestrator
from sgar_mvp.src.runtime_requirements import EnvironmentProfile
from sgar_mvp.src.schema import (
    ArtifactType,
    EvaluationFailureType,
    EvaluationResult,
    EvaluationVerdict,
    ExecutionStrictness,
    Subtask,
    SubtaskOutputContract,
)


SCOPE_FAILURE_TYPES = {
    EvaluationFailureType.MISSING_REQUIRED_CONTENT,
    EvaluationFailureType.CONTRACT_VIOLATION,
    EvaluationFailureType.DEPENDENCY_NOT_USED,
    EvaluationFailureType.EVALUATOR_INCONCLUSIVE,
}


def _subtask(**overrides):
    fields = {
        "id": "extract",
        "role": "Analyst",
        "description": "Extract the source fields.",
        "expected_output": "A list of fields.",
        "artifact_type": ArtifactType.PLAINTEXT,
    }
    return Subtask(**(fields | overrides))


def _evaluation(failure_type=EvaluationFailureType.MISSING_REQUIRED_CONTENT, **feedback):
    return EvaluationResult(
        verdict=EvaluationVerdict.FAIL, confidence=0.9, failure_type=failure_type, **feedback,
    )


@pytest.fixture
def balanced_orchestrator():
    orchestrator = DAGOrchestrator.__new__(DAGOrchestrator)
    orchestrator.execution_strictness = ExecutionStrictness.BALANCED
    return orchestrator


@pytest.mark.parametrize("failure_type", list(EvaluationFailureType), ids=lambda item: item.value)
@pytest.mark.parametrize("feedback_field", ["reason", "repair_hint", "critical_issues"])
@pytest.mark.parametrize(
    ("feedback", "is_downstream"),
    [
        pytest.param("A downstream node should attach the figures.", True, id="english-downstream"),
        pytest.param("后续节点应补充插图。", True, id="chinese-downstream"),
        pytest.param("The required fields are missing from this output.", False, id="node-local"),
    ],
)
def test_scope_warning_requires_eligible_failure_and_scope_feedback(
    balanced_orchestrator, failure_type, feedback_field, feedback, is_downstream,
):
    reason = feedback if feedback_field == "reason" else ""
    fields = {
        "repair_hint": feedback if feedback_field == "repair_hint" else None,
        "critical_issues": [feedback] if feedback_field == "critical_issues" else [],
    }
    actual = balanced_orchestrator._is_evaluator_scope_warning(
        _subtask(), _evaluation(failure_type, **fields), "plaintext", reason,
    )
    assert actual is (is_downstream and failure_type in SCOPE_FAILURE_TYPES)


@pytest.mark.parametrize(
    ("task_fields", "feedback", "is_warning"),
    [
        pytest.param({}, "Unit tests are missing.", True, id="tests-out-of-scope"),
        pytest.param({}, "缺少测试用例。", True, id="chinese-tests-out-of-scope"),
        pytest.param({"role": "QA reviewer"}, "Unit tests are missing.", False, id="role-owns-tests"),
        pytest.param({"description": "Run pytest."}, "Unit tests are missing.", False, id="description-owns-tests"),
        pytest.param({"expected_output": "A test file."}, "Unit tests are missing.", False, id="deliverable-owns-tests"),
        pytest.param({"description": "验证数据。"}, "缺少测试用例。", False, id="chinese-test-task"),
        pytest.param({}, "The final report is missing.", True, id="report-out-of-scope"),
        pytest.param(
            {"description": "Write the final report.", "artifact_type": ArtifactType.MARKDOWN},
            "The final report is missing.", False, id="owns-final-report",
        ),
        pytest.param(
            {"description": "Write source code supporting the final report.", "artifact_type": ArtifactType.CODE},
            "The final report is missing.", True, id="report-mentioned-in-code-task",
        ),
        pytest.param({"expected_output": "最终报告。"}, "缺少最终报告。", False, id="chinese-final-report"),
    ],
)
def test_scope_warning_respects_the_current_nodes_deliverable(
    balanced_orchestrator, task_fields, feedback, is_warning,
):
    subtask = _subtask(**task_fields)
    assert balanced_orchestrator._is_evaluator_scope_warning(
        subtask, _evaluation(), subtask.artifact_type.value, feedback,
    ) is is_warning


@pytest.fixture
def make_orchestrator(tmp_path):
    async def unexpected_provider_call(**_kwargs):
        pytest.fail("This test must use a synthetic evaluator response.")

    transport = AsyncModelTransportPort.from_sender(
        sender=unexpected_provider_call,
        endpoint_identity=ProviderEndpointIdentity.create(
            provider="test",
            base_url="https://provider.test",
            credential_environment_variable="TEST_MODEL_KEY",
            timeout_seconds=10,
        ),
    )

    def create(strictness):
        return DAGOrchestrator(
            llm_api_key="",
            async_model_transport=transport,
            execution_strictness=strictness,
            artifact_dir=str(tmp_path),
            environment_profile=EnvironmentProfile(
                python_executable=sys.executable,
                python_version=sys.version.split()[0],
                docker_available=False,
            ),
        )

    return create


@pytest.mark.parametrize("configured_strictness", ["balanced", "strict"])
@pytest.mark.parametrize("reverse_order", [False, True], ids=["extract-first", "tests-first"])
def test_sibling_nodes_use_one_policy_and_their_own_scope(
    make_orchestrator, configured_strictness, reverse_order,
):
    orchestrator = make_orchestrator(configured_strictness)
    assert orchestrator.execution_strictness is ExecutionStrictness.BALANCED
    feedback = "Unit tests are missing."
    evaluator = AsyncMock(return_value=_evaluation(repair_hint=feedback))
    orchestrator.router_evaluate_result = evaluator
    extract = _subtask(output_contract=SubtaskOutputContract(
        artifact_type=ArtifactType.PLAINTEXT, required_content=["Include the field names."],
    ))
    tests = _subtask(id="tests", description="Write unit tests.", expected_output="Unit tests.")
    nodes = [tests, extract] if reverse_order else [extract, tests]

    async def validate_nodes():
        return {
            node.id: await orchestrator._validate_execution_result(
                node, ExecutionResult(is_success=True, output_data="name, count"),
                "plaintext", "Composite pipeline deliverable",
            )
            for node in nodes
        }

    outcomes = asyncio.run(validate_nodes())
    extract_passed, extract_result = outcomes["extract"]
    assert extract_passed is True
    assert extract_result.cost_metric["evaluation_scope_soft_pass"] is True
    assert extract_result.cost_metric["execution_warnings"] == [{
        "warning_type": "evaluator_scope_warning",
        "reason": feedback,
        "strictness": "balanced",
        "evaluator_failure_type": EvaluationFailureType.MISSING_REQUIRED_CONTENT.value,
    }]
    tests_passed, tests_result = outcomes["tests"]
    assert tests_passed is False
    assert tests_result.cost_metric["failure_type"] == EvaluationFailureType.MISSING_REQUIRED_CONTENT.value
    assert "evaluation_scope_soft_pass" not in tests_result.cost_metric

    assert evaluator.await_count == 2
    node_contracts = {
        call.kwargs["subtask_id"]: call.args[1] for call in evaluator.await_args_list
    }
    assert node_contracts == {
        "extract": "Extract the source fields.\nInclude the field names.",
        "tests": "Write unit tests.",
    }


def test_scope_warning_does_not_bypass_invalid_artifact_format(make_orchestrator):
    orchestrator = make_orchestrator("balanced")
    evaluator = AsyncMock(return_value=_evaluation(repair_hint="A downstream node should attach the figures."))
    orchestrator.router_evaluate_result = evaluator
    node = _subtask(artifact_type=ArtifactType.JSON)
    passed, result = asyncio.run(orchestrator._validate_execution_result(
        node, ExecutionResult(is_success=True, output_data="not valid JSON"), "json", node.expected_output,
    ))
    assert passed is False
    assert result.cost_metric["failure_type"] == "format_invalid"
    assert "evaluation_scope_soft_pass" not in result.cost_metric
    evaluator.assert_not_awaited()
