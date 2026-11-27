"""SmartExecutor diagnostics retain the attempt history without changing retries."""

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
from openai import APIConnectionError, APIStatusError

from sgar_mvp.src import executors
from sgar_mvp.src.model_request_budget import ModelAttemptTimeout, ModelTimeBudgetError
from sgar_mvp.src.model_transport import AsyncModelTransportPort, ProviderEndpointIdentity
from sgar_mvp.src.resource_runtime import (
    ResourceCallResult,
    execution_result_to_resource_result,
    resource_result_to_execution_result,
)


PRIVATE_TEXT = "private-provider-detail"


def _http_error(status, code=None):
    return APIStatusError(
        PRIVATE_TEXT,
        response=httpx.Response(status, request=httpx.Request("POST", "https://provider.test")),
        body={"error": {"code": code, "message": PRIVATE_TEXT}},
    )


def _completion(text="answer", finish_reason="stop", usage=None):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason=finish_reason)],
        usage=usage,
    )


@pytest.fixture
def run_smart(monkeypatch):
    delays = []

    async def sleep(delay):
        delays.append(delay)

    monkeypatch.setattr(executors.asyncio, "sleep", sleep)
    monkeypatch.setattr(executors, "_safe_stream_write", lambda *_: None)
    monkeypatch.setattr(executors, "GLOBAL_CAPABILITY_REGISTRY", SimpleNamespace(
        explicitly_allows=lambda _, capability: capability == "streaming_ok",
        record_error=lambda *_: None,
        record_success=lambda *_: None,
        get=lambda _: SimpleNamespace(temperature_ok=None),
    ))

    def execute(*outcomes, streaming=False):
        payloads = []
        pending = iter(outcomes)

        async def send(*, ledger, context, **payload):
            payloads.append(payload)
            outcome = next(pending)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        transport = AsyncModelTransportPort.from_sender(
            sender=send,
            endpoint_identity=ProviderEndpointIdentity.create(
                provider="test",
                base_url="https://provider.test",
                credential_environment_variable="TEST_MODEL_KEY",
                timeout_seconds=10,
            ),
        )
        executor = executors.SmartExecutor(api_key="", transport=transport)
        result = asyncio.run(executor.execute("Summarize the text", "source", allow_streaming=streaming))
        return result, payloads, delays

    return execute


def test_retry_then_success_preserves_first_failure_and_request(run_smart):
    result, payloads, delays = run_smart(_http_error(429, "rate_limit_exceeded"), _completion())
    assert result.is_success
    assert result.output_data == "answer"
    assert delays == [1]
    assert len(payloads) == 2 and payloads[0] == payloads[1]
    audit = result.cost_metric["transport_audit"]
    assert audit["passed"] is True
    assert audit["attempt_count"] == 2
    assert len(set(audit["request_hashes"])) == 1
    assert audit["retry_responsibilities"] == ["infrastructure"]
    failed, recovered = audit["attempts"]
    assert failed["attempt_no"] == 1
    assert failed["failure_type"] == "provider_rate_limit"
    assert failed["error_type"] == "APIStatusError"
    assert failed["http_status"] == 429
    assert failed["provider_error_code"] == "rate_limit_exceeded"
    assert failed["response_received"] is False
    assert recovered["attempt_no"] == 2
    assert recovered["response_received"] is True
    assert all(record["latency_ms"] >= 0 for record in audit["attempts"])
    assert PRIVATE_TEXT not in json.dumps(audit)


def test_retry_exhaustion_retains_ordered_history_in_resource_result(run_smart):
    connection_error = APIConnectionError(request=httpx.Request("POST", "https://provider.test"))
    result, payloads, delays = run_smart(_http_error(503), _http_error(429), connection_error)
    assert not result.is_success
    assert delays == [1, 2]
    assert len(payloads) == 3 and all(payload == payloads[0] for payload in payloads)
    assert result.cost_metric["failure"]["failure_type"] == "provider_connection_error"
    audit = result.cost_metric["transport_audit"]
    assert [record["attempt_no"] for record in audit["attempts"]] == [1, 2, 3]
    assert [record.get("http_status") for record in audit["attempts"]] == [503, 429, None]
    assert all(not record["response_received"] for record in audit["attempts"])
    canonical = execution_result_to_resource_result(
        result, call_id="test-call", resource_id="model.test.v1", require_structured_failure=True,
    )
    restored = ResourceCallResult.model_validate_json(canonical.model_dump_json())
    assert resource_result_to_execution_result(restored).cost_metric["transport_audit"] == audit


@pytest.mark.parametrize("code", ["context_length_exceeded", "content_filter", PRIVATE_TEXT])
def test_provider_rejection_remains_terminal_and_projects_only_known_codes(run_smart, code):
    result, payloads, delays = run_smart(_http_error(400, code))
    assert not result.is_success
    assert len(payloads) == 1 and not delays
    assert result.cost_metric["failure_type"] == "provider_non_retryable_status"
    attempt, = result.cost_metric["transport_audit"]["attempts"]
    assert attempt["http_status"] == 400
    assert attempt.get("provider_error_code") == (None if code == PRIVATE_TEXT else code)
    assert PRIVATE_TEXT not in json.dumps(attempt)


def test_time_budget_failure_preserves_provider_failure(run_smart, monkeypatch):
    def require_time(_):
        raise ModelTimeBudgetError("retry window exhausted")

    monkeypatch.setattr(executors, "require_retry_time", require_time)
    result, payloads, delays = run_smart(_http_error(429))
    assert not result.is_success
    assert len(payloads) == 1 and not delays
    assert result.cost_metric["failure_type"] == "model_time_budget_exhausted"
    attempt, = result.cost_metric["transport_audit"]["attempts"]
    assert attempt["failure_type"] == "provider_rate_limit"


def test_attempt_deadline_still_stops_without_retrying(run_smart):
    result, payloads, delays = run_smart(ModelAttemptTimeout("deadline reached"))
    assert not result.is_success
    assert len(payloads) == 1 and not delays
    attempt, = result.cost_metric["transport_audit"]["attempts"]
    assert attempt["failure_type"] == "provider_timeout"


@pytest.mark.parametrize("usage_received", [True, False])
def test_interrupted_stream_keeps_only_observed_response_metadata(run_smart, usage_received):
    async def stream():
        yield SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content=PRIVATE_TEXT), finish_reason=None)],
            usage=None,
        )
        if usage_received:
            yield SimpleNamespace(
                choices=[SimpleNamespace(delta=None, finish_reason="content_filter")],
                usage=SimpleNamespace(prompt_tokens=8, completion_tokens=0),
            )
        raise RuntimeError("stream interrupted")

    result, payloads, delays = run_smart(stream(), streaming=True)
    assert not result.is_success and result.output_data == ""
    assert len(payloads) == 1 and payloads[0]["stream"] is True and not delays
    assert result.cost_metric["failure"]["failure_type"] == "model_response_processing_failed"
    audit = result.cost_metric["transport_audit"]
    assert audit["attempts"][0]["response_received"] is True
    assert audit["response_details"] == {
        "finish_reason": "content_filter" if usage_received else None,
        "token_usage": {"prompt_tokens": 8, "completion_tokens": 0} if usage_received else None,
        "output_characters": len(PRIVATE_TEXT),
        "error_type": "RuntimeError",
    }
    assert PRIVATE_TEXT not in json.dumps(audit)


def test_truncation_keeps_usage_and_remains_terminal(run_smart):
    completion = _completion("partial", "length", SimpleNamespace(prompt_tokens=8, completion_tokens=2))
    result, payloads, delays = run_smart(completion)
    assert not result.is_success and result.output_data == ""
    assert len(payloads) == 1 and not delays
    assert result.cost_metric["failure"]["failure_type"] == "provider_truncation"
    assert result.cost_metric["transport_audit"]["response_details"] == {
        "finish_reason": "length",
        "token_usage": {"prompt_tokens": 8, "completion_tokens": 2},
        "output_characters": len("partial"),
    }
