"""Rule-based anomaly detection over the tickets table.

Deliberately does not use the LLM: these are well-defined statistical /
business rules, so a transparent, deterministic implementation is more
trustworthy and auditable than an LLM judgment call, and it keeps this
feature fast and free of model error. (The assessment's LLM requirement
is scoped to NL query handling -- see app/nlq.py.)

Two anomaly families, as called out in the problem statement:
  1. Abnormally long resolution times -- IQR outlier test, computed
     per-category because "normal" resolution time differs a lot
     between e.g. General and Technical tickets.
  2. Unresolved high-priority tickets open longer than a threshold.

A third, response-time outliers, is included as the same statistical
test applied to a different column -- it's "free" given the IQR helper
below and catches a real failure mode (agents not picking up urgent
tickets) that the first two rules don't.
"""
from dataclasses import dataclass, asdict
from typing import Optional

import pandas as pd

from app import database

IQR_MULTIPLIER = 1.5
STALE_HOURS_THRESHOLD = 24
STALE_PRIORITIES = {"High", "Critical"}
STALE_STATUSES = {"Open", "Escalated"}


@dataclass
class Anomaly:
    ticket_id: str
    anomaly_type: str
    reason: str
    severity: str
    details: dict


def _iqr_bounds(series: pd.Series) -> tuple[float, float]:
    q1, q3 = series.quantile([0.25, 0.75])
    iqr = q3 - q1
    return q1 - IQR_MULTIPLIER * iqr, q3 + IQR_MULTIPLIER * iqr


def _long_duration_outliers(df: pd.DataFrame, column: str, anomaly_type: str, group_col: str = "category") -> list[Anomaly]:
    anomalies = []
    valid = df[df[column].notna()]
    for group_value, group_df in valid.groupby(group_col):
        if len(group_df) < 4:
            continue  # too few samples for IQR to be meaningful
        _, upper = _iqr_bounds(group_df[column])
        outliers = group_df[group_df[column] > upper]
        for _, row in outliers.iterrows():
            anomalies.append(
                Anomaly(
                    ticket_id=row["ticket_id"],
                    anomaly_type=anomaly_type,
                    reason=(
                        f"{column.replace('_', ' ')} of {row[column]:.1f}h is far above the "
                        f"typical range for {group_col}='{group_value}' (upper bound {upper:.1f}h)"
                    ),
                    severity="high" if row[column] > upper * 1.5 else "medium",
                    details={
                        column: round(float(row[column]), 2),
                        group_col: group_value,
                        "group_upper_bound_hrs": round(float(upper), 2),
                        "priority": row["priority"],
                        "agent_id": row["agent_id"],
                        "created_at": row["created_at"].isoformat(),
                    },
                )
            )
    return anomalies


def _stale_high_priority(df: pd.DataFrame, now: pd.Timestamp, threshold_hours: int = STALE_HOURS_THRESHOLD) -> list[Anomaly]:
    anomalies = []
    candidates = df[df["status"].isin(STALE_STATUSES) & df["priority"].isin(STALE_PRIORITIES)]
    for _, row in candidates.iterrows():
        age_hours = (now - row["created_at"]).total_seconds() / 3600
        if age_hours > threshold_hours:
            anomalies.append(
                Anomaly(
                    ticket_id=row["ticket_id"],
                    anomaly_type="stale_high_priority",
                    reason=(
                        f"{row['priority']} priority ticket has been '{row['status']}' for "
                        f"{age_hours:.1f}h, exceeding the {threshold_hours}h SLA threshold"
                    ),
                    severity="high" if row["priority"] == "Critical" else "medium",
                    details={
                        "priority": row["priority"],
                        "status": row["status"],
                        "age_hours": round(age_hours, 2),
                        "agent_id": row["agent_id"],
                        "created_at": row["created_at"].isoformat(),
                    },
                )
            )
    return anomalies


def detect_anomalies(
    df: Optional[pd.DataFrame] = None,
    now: Optional[pd.Timestamp] = None,
    stale_hours_threshold: int = STALE_HOURS_THRESHOLD,
) -> list[dict]:
    if df is None:
        df = database.load_dataframe()
    if now is None:
        now = pd.Timestamp(database.reference_time())

    anomalies = []
    anomalies += _long_duration_outliers(df, "resolution_time_hrs", "long_resolution_time")
    anomalies += _long_duration_outliers(df, "response_time_hrs", "long_response_time")
    anomalies += _stale_high_priority(df, now, stale_hours_threshold)

    anomalies.sort(key=lambda a: (a.severity != "high", a.ticket_id))
    return [asdict(a) for a in anomalies]
