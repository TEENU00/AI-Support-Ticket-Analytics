from typing import Any, Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    tickets_loaded: int
    reference_time: str


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=500, examples=["How many tickets are currently open?"])


class QueryResponse(BaseModel):
    question: str
    answer: str
    sql: Optional[str]
    columns: list[str]
    rows: list[dict[str, Any]]
    row_count: int
    warning: Optional[str] = None


class AnomalyItem(BaseModel):
    ticket_id: str
    anomaly_type: str
    reason: str
    severity: str
    details: dict[str, Any]


class AnomalyResponse(BaseModel):
    count: int
    anomalies: list[AnomalyItem]


class TicketItem(BaseModel):
    ticket_id: str
    created_at: str
    category: str
    priority: str
    status: str
    response_time_hrs: float
    resolution_time_hrs: Optional[float]
    agent_id: str
    customer_rating: Optional[float]
    issue_summary: str


class TicketListResponse(BaseModel):
    count: int
    total: int
    tickets: list[TicketItem]


class StatsResponse(BaseModel):
    total_tickets: int
    by_status: dict[str, int]
    by_priority: dict[str, int]
    by_category: dict[str, int]
    avg_resolution_time_hrs: Optional[float]
    avg_customer_rating: Optional[float]
    avg_rating_by_agent: dict[str, float]
