"""Defense-in-depth validation for LLM-generated SQL. Two independent layers:
  1. Static validation here (reject anything that isn't a single SELECT
     against the allowed table, before it's ever executed).
  2. The connection itself is opened read-only (see app/database execute
     path below), so even a validation gap can't mutate data.
"""
import re
import sqlite3
from pathlib import Path

from app import config

FORBIDDEN_KEYWORDS = (
    "insert", "update", "delete", "drop", "alter", "create", "attach",
    "detach", "pragma", "replace", "vacuum", "reindex", "trigger",
)


class UnsafeSQLError(ValueError):
    pass


def balance_parentheses(sql: str) -> str:
    """Small instruct models occasionally emit one extra/missing
    parenthesis in longer boolean expressions (observed: a stray ')'
    after a nested OR/AND group). Rather than burn an LLM retry
    round-trip on something mechanical, repair it deterministically:
    drop unmatched ')' as they're encountered, and append any still-open
    '(' at the end. Parens inside single-quoted string literals are left
    untouched. A no-op on already-balanced SQL."""
    out = []
    depth = 0
    in_string = False
    for ch in sql:
        if ch == "'":
            in_string = not in_string
            out.append(ch)
            continue
        if in_string:
            out.append(ch)
            continue
        if ch == "(":
            depth += 1
            out.append(ch)
        elif ch == ")":
            if depth == 0:
                continue  # unmatched close; drop it
            depth -= 1
            out.append(ch)
        else:
            out.append(ch)
    if depth > 0:
        out.append(")" * depth)
    return "".join(out)


def validate_select_only(sql: str) -> str:
    """Raise UnsafeSQLError if `sql` is not a single, safe SELECT statement.
    Returns the (trimmed) SQL unchanged on success."""
    cleaned = sql.strip().rstrip(";").strip()
    if not cleaned:
        raise UnsafeSQLError("Empty SQL query.")

    statements = [s for s in cleaned.split(";") if s.strip()]
    if len(statements) != 1:
        raise UnsafeSQLError("Only a single SQL statement is allowed.")

    lowered = cleaned.lower()
    if not re.match(r"^\s*select\b", lowered):
        raise UnsafeSQLError("Only SELECT statements are allowed.")

    for kw in FORBIDDEN_KEYWORDS:
        if re.search(rf"\b{kw}\b", lowered):
            raise UnsafeSQLError(f"Keyword '{kw}' is not allowed in generated SQL.")

    if "tickets" not in lowered:
        raise UnsafeSQLError("Query must reference the `tickets` table.")

    return cleaned


def run_readonly_query(sql: str, sqlite_path: Path = config.SQLITE_PATH) -> tuple[list[str], list[dict]]:
    """Execute `sql` against the SQLite file opened strictly read-only --
    a write attempt raises sqlite3.OperationalError regardless of what
    validate_select_only missed."""
    uri = f"file:{sqlite_path}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    try:
        cursor = conn.execute(sql)
        columns = [d[0] for d in cursor.description] if cursor.description else []
        rows = [dict(row) for row in cursor.fetchall()]
        return columns, rows
    finally:
        conn.close()
