import pandas as pd

from app.anomaly import detect_anomalies

COLUMNS = [
    "ticket_id", "created_at", "category", "priority", "status",
    "response_time_hrs", "resolution_time_hrs", "agent_id", "customer_rating", "issue_summary",
]


def _row(ticket_id, created_at, category="General", priority="Low", status="Resolved",
         response_time_hrs=1.0, resolution_time_hrs=5.0, agent_id="AGT-01", customer_rating=4.0,
         issue_summary="x"):
    return dict(zip(COLUMNS, [
        ticket_id, pd.Timestamp(created_at), category, priority, status,
        response_time_hrs, resolution_time_hrs, agent_id, customer_rating, issue_summary,
    ]))


def test_flags_long_resolution_time_outlier():
    rows = [_row(f"TKT-{i:03d}", "2024-01-01 00:00", resolution_time_hrs=4.0 + i * 0.1) for i in range(10)]
    rows.append(_row("TKT-999", "2024-01-01 00:00", resolution_time_hrs=500.0))
    df = pd.DataFrame(rows)

    anomalies = detect_anomalies(df, now=pd.Timestamp("2024-01-02 00:00"))
    flagged_ids = {a["ticket_id"] for a in anomalies if a["anomaly_type"] == "long_resolution_time"}
    assert "TKT-999" in flagged_ids
    assert "TKT-000" not in flagged_ids


def test_flags_stale_high_priority_ticket():
    rows = [
        _row("TKT-001", "2024-01-01 00:00", priority="Critical", status="Open",
             resolution_time_hrs=None, customer_rating=None),
        _row("TKT-002", "2024-01-01 23:00", priority="Critical", status="Open",
             resolution_time_hrs=None, customer_rating=None),
        _row("TKT-003", "2024-01-01 00:00", priority="Low", status="Open",
             resolution_time_hrs=None, customer_rating=None),
    ]
    df = pd.DataFrame(rows)

    anomalies = detect_anomalies(df, now=pd.Timestamp("2024-01-02 06:00"))
    stale = {a["ticket_id"] for a in anomalies if a["anomaly_type"] == "stale_high_priority"}
    assert stale == {"TKT-001"}


def test_resolved_tickets_not_flagged_as_stale():
    rows = [_row("TKT-001", "2020-01-01 00:00", priority="Critical", status="Resolved")]
    df = pd.DataFrame(rows)
    anomalies = detect_anomalies(df, now=pd.Timestamp("2024-01-02 00:00"))
    assert all(a["anomaly_type"] != "stale_high_priority" for a in anomalies)
