import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from app import anomaly, config, database, nlq
from app.schemas import (
    AnomalyResponse,
    HealthResponse,
    QueryRequest,
    QueryResponse,
    StatsResponse,
    TicketListResponse,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    database.build_sqlite()
    logger.info("SQLite database built from %s", config.DATA_CSV_PATH)
    yield


app = FastAPI(
    title="AI Support Ticket Analytics API",
    description="NL query, anomaly detection, and ticket browsing over a customer support ticket dataset.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health() -> HealthResponse:
    with database.get_connection() as conn:
        row = conn.execute(f"SELECT COUNT(*) AS n FROM {database.TABLE_NAME}").fetchone()
    return HealthResponse(
        status="ok",
        tickets_loaded=row["n"],
        reference_time=database.reference_time().isoformat(),
    )


@app.post("/query", response_model=QueryResponse, tags=["nl-query"])
def query(request: QueryRequest) -> QueryResponse:
    try:
        result = nlq.answer_question(request.question)
    except nlq.NLQueryError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected error answering NL query: %r", request.question)
        raise HTTPException(status_code=500, detail="Internal error answering the question.") from exc
    return QueryResponse(question=request.question, **result)


@app.get("/anomalies", response_model=AnomalyResponse, tags=["anomalies"])
def get_anomalies(
    anomaly_type: str | None = Query(None, description="Filter: long_resolution_time | long_response_time | stale_high_priority"),
    severity: str | None = Query(None, description="Filter: high | medium"),
) -> AnomalyResponse:
    items = anomaly.detect_anomalies()
    if anomaly_type:
        items = [a for a in items if a["anomaly_type"] == anomaly_type]
    if severity:
        items = [a for a in items if a["severity"] == severity]
    return AnomalyResponse(count=len(items), anomalies=items)


@app.get("/tickets", response_model=TicketListResponse, tags=["tickets"])
def list_tickets(
    status: str | None = None,
    priority: str | None = None,
    category: str | None = None,
    agent_id: str | None = None,
    limit: int = Query(50, ge=1, le=config.MAX_RESULT_ROWS),
    offset: int = Query(0, ge=0),
) -> TicketListResponse:
    clauses, params = [], []
    for col, value in (("status", status), ("priority", priority), ("category", category), ("agent_id", agent_id)):
        if value:
            clauses.append(f"{col} = ?")
            params.append(value)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""

    with database.get_connection() as conn:
        total = conn.execute(f"SELECT COUNT(*) AS n FROM {database.TABLE_NAME} {where}", params).fetchone()["n"]
        rows = conn.execute(
            f"SELECT * FROM {database.TABLE_NAME} {where} ORDER BY created_at LIMIT ? OFFSET ?",
            [*params, limit, offset],
        ).fetchall()

    return TicketListResponse(count=len(rows), total=total, tickets=[dict(r) for r in rows])


@app.get("/stats", response_model=StatsResponse, tags=["tickets"])
def stats() -> StatsResponse:
    with database.get_connection() as conn:
        def counts(column: str) -> dict:
            return {r[column]: r["n"] for r in conn.execute(
                f"SELECT {column}, COUNT(*) AS n FROM {database.TABLE_NAME} GROUP BY {column}"
            )}

        avg_resolution = conn.execute(
            f"SELECT AVG(resolution_time_hrs) AS v FROM {database.TABLE_NAME} WHERE resolution_time_hrs IS NOT NULL"
        ).fetchone()["v"]
        avg_rating = conn.execute(
            f"SELECT AVG(customer_rating) AS v FROM {database.TABLE_NAME} WHERE customer_rating IS NOT NULL"
        ).fetchone()["v"]
        total = conn.execute(f"SELECT COUNT(*) AS n FROM {database.TABLE_NAME}").fetchone()["n"]
        rating_by_agent = {
            r["agent_id"]: r["v"]
            for r in conn.execute(
                f"""SELECT agent_id, AVG(customer_rating) AS v FROM {database.TABLE_NAME}
                    WHERE customer_rating IS NOT NULL GROUP BY agent_id"""
            )
        }
        by_status = counts("status")
        by_priority = counts("priority")
        by_category = counts("category")

    return StatsResponse(
        total_tickets=total,
        by_status=by_status,
        by_priority=by_priority,
        by_category=by_category,
        avg_resolution_time_hrs=round(avg_resolution, 2) if avg_resolution is not None else None,
        avg_customer_rating=round(avg_rating, 2) if avg_rating is not None else None,
        avg_rating_by_agent={k: round(v, 2) for k, v in rating_by_agent.items()},
    )
