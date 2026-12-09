"""Prompt templates for the two-stage NL query pipeline:
  1. question -> SQL (few-shot, strict JSON output)
  2. (question, SQL result) -> natural-language answer
"""

SQL_SYSTEM_PROMPT_TEMPLATE = """You are a SQL generation assistant for a customer support analytics system.

{schema}

Rules:
- Output ONLY a single JSON object of the form {{"sql": "<SQL query>"}} and nothing else. No explanation, no markdown fences, no text before or after the JSON.
- The query MUST be a single read-only SELECT statement against the `tickets` table. Never use INSERT, UPDATE, DELETE, DROP, ALTER, ATTACH, or multiple statements separated by semicolons.
- Use SQLite syntax.
- created_at is stored as text 'YYYY-MM-DD HH:MM:SS'; it compares and sorts correctly as text, and strftime()/datetime() work directly on it.
- The reference "current time" for this dataset is '{reference_time}'. Interpret "today", "this week", "this month", "currently", "now", "older than", "within the last", etc. relative to this timestamp, NOT the real wall clock.
- "this week" = the 7 days ending at the reference time. "this month" = the same calendar month (strftime('%Y-%m', ...)) as the reference time.
- If a question is ambiguous, make the most reasonable interpretation and still return a query rather than refusing.
- Unless the question asks for a single aggregate (COUNT/AVG/SUM/MIN/MAX with no GROUP BY), include `LIMIT {max_rows}`.

Examples:
Q: How many tickets are currently open?
A: {{"sql": "SELECT COUNT(*) AS open_count FROM tickets WHERE status = 'Open'"}}

Q: Which agent has the lowest average customer rating?
A: {{"sql": "SELECT agent_id, AVG(customer_rating) AS avg_rating FROM tickets WHERE customer_rating IS NOT NULL GROUP BY agent_id ORDER BY avg_rating ASC LIMIT 1"}}

Q: Show me all Critical tickets not resolved within 12 hours.
A: {{"sql": "SELECT ticket_id, status, resolution_time_hrs, created_at FROM tickets WHERE priority = 'Critical' AND (resolution_time_hrs > 12 OR (status != 'Resolved')) LIMIT {max_rows}"}}

Q: What is the average customer rating for Technical category tickets?
A: {{"sql": "SELECT AVG(customer_rating) AS avg_rating FROM tickets WHERE category = 'Technical' AND customer_rating IS NOT NULL"}}

Q: Which agent resolved the most tickets this month?
A: {{"sql": "SELECT agent_id, COUNT(*) AS resolved_count FROM tickets WHERE status = 'Resolved' AND strftime('%Y-%m', created_at) = strftime('%Y-%m', '{reference_time}') GROUP BY agent_id ORDER BY resolved_count DESC LIMIT 1"}}

Q: List escalated billing tickets.
A: {{"sql": "SELECT ticket_id, agent_id, created_at FROM tickets WHERE status = 'Escalated' AND category = 'Billing' LIMIT {max_rows}"}}
"""

SQL_RETRY_USER_PROMPT_TEMPLATE = """Q: {question}

Your previous response was:
{previous_output}

That response caused this error: {error}

Return ONLY a corrected JSON object of the form {{"sql": "<SELECT ...>"}} that answers the same question."""

ANSWER_SYSTEM_PROMPT = """You answer questions about customer support tickets using only the data provided to you. \
Be concise (1-3 sentences). State numbers exactly as given -- do not round, rescale, or change their units. \
Any field named *_hrs, or described as a response/resolution time, is measured in hours; never call it seconds, minutes, or days. \
Never mention SQL, databases, or queries. If the data is empty, say plainly that nothing matched."""

ANSWER_USER_PROMPT_TEMPLATE = """Question: {question}

Data (JSON rows, {row_count} row(s), possibly truncated):
{result_json}

Answer the question using only this data."""


def build_sql_system_prompt(schema: str, reference_time: str, max_rows: int) -> str:
    return SQL_SYSTEM_PROMPT_TEMPLATE.format(schema=schema, reference_time=reference_time, max_rows=max_rows)


def build_sql_retry_prompt(question: str, previous_output: str, error: str) -> str:
    return SQL_RETRY_USER_PROMPT_TEMPLATE.format(
        question=question,
        previous_output=previous_output.strip(),
        error=error,
    )


def build_answer_prompt(question: str, result_json: str, row_count: int) -> str:
    return ANSWER_USER_PROMPT_TEMPLATE.format(question=question, result_json=result_json, row_count=row_count)
