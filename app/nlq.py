"""Orchestrates the natural-language query pipeline:

  question --[keyword check]--> "about anomalies?"
      yes --> app.anomaly.detect_anomalies() directly (deterministic, already built)
      no  --> question --[LLM, few-shot]--> SQL --[validate + execute, read-only]--> rows

  (question, rows) --[LLM, only for small results]--> natural-language answer

Anomaly questions are routed to the existing rule-based detector instead
of asking the LLM to invent an "anomaly" SQL query: it has no notion of
the IQR/SLA rules that actually define one here, so letting it guess
produced confident-sounding but meaningless queries in testing.

One self-correction retry: if the generated SQL is unsafe, malformed, or
fails to execute, the error is fed back to the model for a single
corrected attempt. If that also fails, we return a graceful structured
error instead of a 500 or a hallucinated answer.
"""
import json
import logging
import re

from app import anomaly, config, database
from app.llm import get_provider, prompts
from app.llm.base import LLMProvider
from app.sql_safety import balance_parentheses, run_readonly_query, validate_select_only

logger = logging.getLogger(__name__)

_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)

# Rows beyond this count aren't fed to the answer-phrasing LLM call: a
# small model asked to summarize a large JSON blob was observed to just
# echo the question back instead of answering (likely a form of context
# overload). A templated count-based answer is accurate where an LLM
# guess over that much data isn't, and the full table is still returned
# to the caller regardless.
ANSWER_LLM_ROW_THRESHOLD = 5

ANOMALY_KEYWORDS = ("anomal", "outlier", "unusual", "abnormal")


class NLQueryError(Exception):
    pass


def _try_parse_json(blob: str) -> dict | None:
    candidates = [blob]
    # Small instruct models frequently drop the closing double-quote on the
    # "sql" value when it ends right after a single-quoted SQL literal,
    # e.g. `..."status = 'Escalated'}` instead of `...'Escalated'"}`.
    # Repairing that one specific, observed failure mode is cheap and
    # avoids burning a whole retry round-trip on it.
    stripped = blob.rstrip()
    if stripped.endswith("}") and not stripped[:-1].rstrip().endswith('"'):
        candidates.append(stripped[:-1].rstrip() + '"}')
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    return None


def _extract_sql(raw_text: str) -> str:
    match = _JSON_OBJECT_RE.search(raw_text)
    if not match:
        raise NLQueryError(f"model did not return a JSON object: {raw_text!r}")
    obj = _try_parse_json(match.group(0))
    if obj is None:
        raise NLQueryError(f"model returned invalid JSON: {raw_text!r}")
    sql = obj.get("sql")
    if not sql or not isinstance(sql, str):
        raise NLQueryError(f"model JSON missing a 'sql' string field: {obj!r}")
    return sql


def _parse_validate_execute(raw_text: str) -> tuple[str, list[str], list[dict]]:
    sql = balance_parentheses(_extract_sql(raw_text))
    sql = validate_select_only(sql)
    columns, rows = run_readonly_query(sql)
    return sql, columns, rows


def _generate_answer_text(provider: LLMProvider, question: str, rows: list[dict]) -> str:
    # Exactly one row (the common case: COUNT/AVG/SUM, or a single
    # best/worst-agent lookup) is phrased by template, not the LLM: in
    # testing, even a single scalar value was sometimes misread by the
    # small model (e.g. reporting "1" -- the row count -- instead of the
    # actual column value). The template reads the value directly, so
    # it cannot get this wrong. The LLM is used only where it adds real
    # value: turning a handful of rows into one summary sentence.
    if len(rows) <= 1 or len(rows) > ANSWER_LLM_ROW_THRESHOLD:
        return _template_answer(rows)
    try:
        prompt = prompts.build_answer_prompt(
            question=question,
            result_json=json.dumps(rows, default=str),
            row_count=len(rows),
        )
        answer = provider.complete(prompts.ANSWER_SYSTEM_PROMPT, prompt, max_new_tokens=150).strip()
        if answer:
            return answer
    except Exception:
        logger.exception("Answer-phrasing LLM call failed; falling back to a templated answer")
    return _template_answer(rows)


def _template_answer(rows: list[dict]) -> str:
    if not rows:
        return "No tickets matched that question."
    if len(rows) == 1:
        parts = [f"{col.replace('_', ' ')}: {value}" for col, value in rows[0].items()]
        return "; ".join(parts)
    return f"Found {len(rows)} matching result(s); see the data table for details."


def _is_anomaly_question(question: str) -> bool:
    lowered = question.lower()
    return any(kw in lowered for kw in ANOMALY_KEYWORDS)


def _filter_anomalies_by_time_window(items: list[dict], question: str) -> list[dict]:
    """"this week" / "today" in an anomaly question filters by the
    anomalous ticket's created_at, relative to the dataset's reference
    time (see app.database.reference_time)."""
    lowered = question.lower()
    if "this week" in lowered:
        window_days = 7
    elif "today" in lowered:
        window_days = 1
    else:
        return items

    import datetime as _dt
    now = database.reference_time()
    cutoff = now - _dt.timedelta(days=window_days)
    return [
        item for item in items
        if _dt.datetime.fromisoformat(item["details"]["created_at"]) >= cutoff
    ]


def _answer_anomaly_question(question: str, provider: LLMProvider) -> dict:
    items = _filter_anomalies_by_time_window(anomaly.detect_anomalies(), question)
    truncated = items[: config.MAX_RESULT_ROWS]
    columns = ["ticket_id", "anomaly_type", "reason", "severity", "created_at"]
    rows = [
        {**{k: item[k] for k in ("ticket_id", "anomaly_type", "reason", "severity")},
         "created_at": item["details"]["created_at"]}
        for item in truncated
    ]
    answer = _generate_answer_text(provider, question, rows)
    return {
        "answer": answer,
        "sql": None,
        "columns": columns,
        "rows": rows,
        "row_count": len(items),
    }


def answer_question(question: str, provider: LLMProvider | None = None) -> dict:
    """Returns {answer, sql, columns, rows, row_count, warning?}."""
    if not question or not question.strip():
        raise NLQueryError("question must not be empty")

    provider = provider or get_provider()

    if _is_anomaly_question(question):
        return _answer_anomaly_question(question, provider)

    reference_time = database.reference_time().strftime("%Y-%m-%d %H:%M:%S")
    schema = database.table_schema_sql()
    system_prompt = prompts.build_sql_system_prompt(schema, reference_time, config.MAX_RESULT_ROWS)

    raw = provider.complete(system_prompt, f"Q: {question}\nA:", max_new_tokens=200)
    try:
        sql, columns, rows = _parse_validate_execute(raw)
    except Exception as first_error:
        logger.info("First SQL attempt failed (%s); retrying once with error feedback", first_error)
        retry_prompt = prompts.build_sql_retry_prompt(question, raw, str(first_error))
        raw_retry = provider.complete(system_prompt, retry_prompt, max_new_tokens=200)
        try:
            sql, columns, rows = _parse_validate_execute(raw_retry)
        except Exception as second_error:
            logger.warning("NL query failed after retry: %s", second_error)
            return {
                "answer": "I couldn't translate that question into a valid, safe query. Try rephrasing it.",
                "sql": None,
                "columns": [],
                "rows": [],
                "row_count": 0,
                "warning": str(second_error),
            }

    truncated_rows = rows[: config.MAX_RESULT_ROWS]
    answer = _generate_answer_text(provider, question, truncated_rows)

    return {
        "answer": answer,
        "sql": sql,
        "columns": columns,
        "rows": truncated_rows,
        "row_count": len(rows),
    }
