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
