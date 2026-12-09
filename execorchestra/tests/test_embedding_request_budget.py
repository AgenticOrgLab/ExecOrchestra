import pytest

from sgar_mvp.src.embedding_runtime import (
    EmbeddingRequestBudget,
    EmbeddingRequestLimitError,
    authorize_embedding_request,
    embedding_request_budget,
)


def test_remaining_is_none_for_unlimited_budget():
    budget = EmbeddingRequestBudget()
    assert budget.remaining() is None

    budget.authorize(model_id="embedding", input_count=3)

    assert budget.remaining() is None


def test_remaining_is_zero_for_zero_limit():
    budget = EmbeddingRequestBudget(max_requests=0)
    assert budget.remaining() == 0
    assert budget.summary()["blocked_request_count"] == 0


def test_remaining_tracks_authorization_without_changing_counters():
    with embedding_request_budget(2) as budget:
        assert budget.remaining() == 2
        authorize_embedding_request(model_id="embedding", input_count=3)
        assert budget.remaining() == 1
        authorize_embedding_request(model_id="embedding", input_count=2)

        after_authorization = budget.summary()
        assert budget.remaining() == 0
        assert budget.summary() == after_authorization

        with pytest.raises(EmbeddingRequestLimitError):
            authorize_embedding_request(model_id="embedding", input_count=1)

        assert budget.remaining() == 0
        summary = budget.summary()
        assert summary["started_request_count"] == 2
        assert summary["input_count"] == 5
        assert summary["blocked_request_count"] == 1


@pytest.mark.parametrize("max_requests", [None, 1_002])
def test_transport_history_keeps_the_latest_thousand_requests(max_requests):
    budget = EmbeddingRequestBudget(max_requests=max_requests)
    for _ in range(1_000):
        budget.authorize(model_id="embedding", input_count=3)

    at_capacity = budget.summary()
    assert len(at_capacity["transports"]) == 1_000
    assert at_capacity["omitted_transport_count"] == 0
    assert budget.remaining() == (None if max_requests is None else 2)

    for _ in range(2):
        budget.authorize(model_id="embedding", input_count=3)

    assert len(budget.transports) == 1_000
    summary = budget.summary()
    assert isinstance(summary["transports"], list)
    assert summary["omitted_transport_count"] == 2
    assert [record["request_number"] for record in summary["transports"]] == list(range(3, 1_003))
    assert summary["started_request_count"] == 1_002
    assert summary["input_count"] == 3_006
    assert summary["blocked_request_count"] == 0
    assert budget.remaining() == (None if max_requests is None else 0)

    if max_requests is not None:
        with pytest.raises(EmbeddingRequestLimitError):
            budget.authorize(model_id="embedding", input_count=3)
        assert budget.summary() == {**summary, "blocked_request_count": 1}
        assert budget.remaining() == 0


def test_transport_history_can_be_initialized_with_existing_records():
    history = [
        {"request_number": number, "model_id": "embedding", "input_count": 1}
        for number in range(1, 1_002)
    ]

    budget = EmbeddingRequestBudget(started_request_count=1_001, input_count=1_001, transports=history)

    assert len(history) == 1_001
    assert len(budget.transports) == 1_000
    assert budget.summary()["transports"] == history[1:]
    assert budget.summary()["omitted_transport_count"] == 1
