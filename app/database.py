"""CSV ingestion into a queryable SQLite database.

The whole dataset easily fits in memory, but we still materialize it as
SQLite (rather than just a DataFrame) because:
  * it gives the LLM-generated SQL a real, safely-sandboxable query
    surface (read-only file, SELECT-only enforcement in app/llm),
  * it is trivially swappable for a server DB (Postgres, etc.) later --
    only this module changes.
"""
import datetime
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import pandas as pd

from app import config

TABLE_NAME = "tickets"

EXPECTED_COLUMNS = [
    "ticket_id",
    "created_at",
    "category",
    "priority",
    "status",
    "response_time_hrs",
    "resolution_time_hrs",
    "agent_id",
    "customer_rating",
    "issue_summary",
]


def load_dataframe(csv_path: Path = config.DATA_CSV_PATH) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    missing = set(EXPECTED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"support_tickets.csv is missing expected columns: {sorted(missing)}")

    df["created_at"] = pd.to_datetime(df["created_at"], errors="raise")
    df["response_time_hrs"] = pd.to_numeric(df["response_time_hrs"], errors="coerce")
    df["resolution_time_hrs"] = pd.to_numeric(df["resolution_time_hrs"], errors="coerce")
    df["customer_rating"] = pd.to_numeric(df["customer_rating"], errors="coerce")

    valid_status = {"Open", "Resolved", "Escalated"}
    bad_status = set(df["status"].unique()) - valid_status
    if bad_status:
        raise ValueError(f"Unexpected status values in dataset: {bad_status}")

    return df


def build_sqlite(csv_path: Path = config.DATA_CSV_PATH, sqlite_path: Path = config.SQLITE_PATH) -> None:
    """(Re)build the SQLite file from the source CSV. Safe to call repeatedly;
    always reflects the current CSV, so restarting the app picks up data edits."""
    df = load_dataframe(csv_path)
    sqlite_path.parent.mkdir(parents=True, exist_ok=True)
    if sqlite_path.exists():
        sqlite_path.unlink()

    conn = sqlite3.connect(sqlite_path)
    try:
        df.to_sql(TABLE_NAME, conn, index=False, if_exists="replace")
        conn.execute(f"CREATE INDEX idx_status ON {TABLE_NAME}(status)")
        conn.execute(f"CREATE INDEX idx_priority ON {TABLE_NAME}(priority)")
        conn.execute(f"CREATE INDEX idx_agent ON {TABLE_NAME}(agent_id)")
        conn.commit()
    finally:
        conn.close()


@contextmanager
def get_connection(sqlite_path: Path = config.SQLITE_PATH) -> Iterator[sqlite3.Connection]:
    if not sqlite_path.exists():
        build_sqlite(sqlite_path=sqlite_path)
    conn = sqlite3.connect(sqlite_path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def reference_time() -> datetime.datetime:
    """See app.config.REFERENCE_TIME_OVERRIDE for why this isn't just utcnow()."""
    if config.REFERENCE_TIME_OVERRIDE:
        return datetime.datetime.fromisoformat(config.REFERENCE_TIME_OVERRIDE)
    with get_connection() as conn:
        row = conn.execute(f"SELECT MAX(created_at) AS max_ts FROM {TABLE_NAME}").fetchone()
    return datetime.datetime.fromisoformat(row["max_ts"])


def table_schema_sql() -> str:
    """Human-readable schema, used verbatim in the LLM prompt so the model
    knows exactly which columns/types/values it may use in generated SQL."""
    return f"""
Table: {TABLE_NAME}
Columns:
  ticket_id            TEXT    e.g. 'TKT-001'
  created_at           TEXT    ISO datetime 'YYYY-MM-DD HH:MM:SS', ticket creation time
  category             TEXT    one of 'Billing', 'Technical', 'General'
  priority             TEXT    one of 'Low', 'Medium', 'High', 'Critical'
  status               TEXT    one of 'Open', 'Resolved', 'Escalated'
  response_time_hrs    REAL    hours from creation to first agent response
  resolution_time_hrs  REAL    hours from creation to resolution; NULL if not resolved
  agent_id             TEXT    e.g. 'AGT-04'
  customer_rating      REAL    1-5 satisfaction score; NULL if not resolved
  issue_summary        TEXT    free-text description
""".strip()
