"""Tests the NL-query orchestration logic with a scripted stub LLM, so
they run in milliseconds and don't depend on model weights being
downloaded. See tests/test_llm_integration.py for a slower end-to-end
test against the real local model."""
from app import database, nlq
from app.llm.base import LLMProvider


class StubProvider(LLMProvider):
    """Returns canned responses in sequence, one per `complete()` call."""

    def __init__(self, responses: list[str]):
        self.responses = list(responses)
        self.calls: list[tuple[str, str]] = []

    def complete(self, system_prompt: str, user_prompt: str, max_new_tokens: int = 256) -> str:
        self.calls.append((system_prompt, user_prompt))
        if not self.responses:
            raise AssertionError("StubProvider ran out of scripted responses")
        return self.responses.pop(0)


def setup_module(module):
    database.build_sqlite()


def test_happy_path_scalar_answer_uses_template_not_llm():
    # Single-row results are phrased by a deterministic template, not the
    # LLM (a small model was observed to misread the value out of a
    # single-row JSON blob) -- so only one scripted response is needed.
    provider = StubProvider([
        '{"sql": "SELECT COUNT(*) AS open_count FROM tickets WHERE status = \'Open\'"}',
    ])
    result = nlq.answer_question("How many tickets are open?", provider=provider)
    assert result["sql"].startswith("SELECT COUNT(*)")
    assert result["row_count"] == 1
    assert result["answer"] == "open count: 111"
    assert len(provider.calls) == 1


def test_retries_once_on_bad_sql_then_succeeds():
    provider = StubProvider([
        '{"sql": "SELECT * FORM tickets"}',  # typo: FORM instead of FROM
        '{"sql": "SELECT COUNT(*) AS n FROM tickets"}',
    ])
    result = nlq.answer_question("How many tickets are there in total?", provider=provider)
    assert result["row_count"] == 1
    assert len(provider.calls) == 2  # first attempt, retry (single-row answer is templated)


def test_returns_graceful_error_after_failed_retry():
    provider = StubProvider([
        "not json at all",
        "still not json",
    ])
    result = nlq.answer_question("gibberish question", provider=provider)
    assert result["sql"] is None
    assert result["row_count"] == 0
    assert "warning" in result
    assert "couldn't translate" in result["answer"].lower()


def test_rejects_non_select_even_if_llm_tries():
    provider = StubProvider([
        '{"sql": "DELETE FROM tickets"}',
        '{"sql": "DROP TABLE tickets"}',
    ])
    result = nlq.answer_question("delete everything", provider=provider)
    assert result["sql"] is None
    with database.get_connection() as conn:
        assert conn.execute("SELECT COUNT(*) AS n FROM tickets").fetchone()["n"] == 500


def test_large_result_set_skips_llm_phrasing_and_uses_template():
    provider = StubProvider([
        '{"sql": "SELECT ticket_id FROM tickets LIMIT 50"}',
        # deliberately no second scripted response: if the code tried to
        # call the LLM again for phrasing, StubProvider would raise.
    ])
    result = nlq.answer_question("list tickets", provider=provider)
    assert result["row_count"] == 50
    assert "Found 50 matching result" in result["answer"]


def test_anomaly_question_routes_to_detector_not_llm_sql():
    provider = StubProvider([])  # anomaly path should make zero SQL-generation calls
    result = nlq.answer_question("Are there any anomalies in resolution times?", provider=provider)
    assert result["sql"] is None
    assert result["row_count"] > 0
    assert all(c in result["columns"] for c in ("ticket_id", "anomaly_type", "severity"))


def test_json_missing_closing_quote_is_repaired():
    provider = StubProvider([
        '{"sql": "SELECT COUNT(*) AS n FROM tickets WHERE category = \'Billing\'}',  # missing closing "
    ])
    result = nlq.answer_question("billing tickets?", provider=provider)
    assert result["sql"] is not None
    assert len(provider.calls) == 1  # no retry needed; repaired on first attempt


def test_empty_question_raises():
    import pytest
    with pytest.raises(nlq.NLQueryError):
        nlq.answer_question("   ", provider=StubProvider([]))
