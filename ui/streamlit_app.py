"""Minimal Streamlit UI for the ticket analytics system. Talks to the
FastAPI backend over HTTP so the UI and API stay independently
deployable (and so the UI contains no business logic of its own)."""
import os

import pandas as pd
import requests
import streamlit as st

API_BASE_URL = os.environ.get("API_BASE_URL", "http://localhost:8000")

st.set_page_config(page_title="Support Ticket Analytics", layout="wide")
st.title("Support Ticket Analytics")
st.caption(f"Backend: {API_BASE_URL}")


def _get(path: str, **params):
    resp = requests.get(f"{API_BASE_URL}{path}", params=params, timeout=60)
    resp.raise_for_status()
    return resp.json()


def _post(path: str, json_body: dict):
    resp = requests.post(f"{API_BASE_URL}{path}", json=json_body, timeout=120)
    resp.raise_for_status()
    return resp.json()


tab_ask, tab_anomalies, tab_overview = st.tabs(["Ask a question", "Anomalies", "Dataset overview"])

with tab_ask:
    st.subheader("Ask a question about the ticket data")
    examples = [
        "How many tickets are currently open?",
        "Which agent has the lowest average customer rating?",
        "Show me all Critical tickets not resolved within 12 hours.",
        "What is the average customer rating for Technical category tickets?",
        "Which agent resolved the most tickets this month?",
    ]
    chosen_example = st.selectbox("Or pick an example query", ["(type your own)"] + examples)
    default_text = "" if chosen_example == "(type your own)" else chosen_example
    question = st.text_input("Your question", value=default_text)

    if st.button("Ask", type="primary") and question.strip():
        try:
            with st.spinner("Thinking... (first query loads the model and can take a while)"):
                result = _post("/query", {"question": question})
        except requests.RequestException as exc:
            st.error(f"Request to the API failed: {exc}")
        else:
            st.success(result["answer"])
            if result.get("warning"):
                st.warning(result["warning"])
            if result["sql"]:
                with st.expander("Generated SQL"):
                    st.code(result["sql"], language="sql")
            if result["rows"]:
                st.dataframe(pd.DataFrame(result["rows"]), use_container_width=True)
            st.caption(f"{result['row_count']} row(s) matched.")

with tab_anomalies:
    st.subheader("Flagged anomalies")
    col1, col2 = st.columns(2)
    with col1:
        anomaly_type = st.selectbox(
            "Type", ["(all)", "long_resolution_time", "long_response_time", "stale_high_priority"]
        )
    with col2:
        severity = st.selectbox("Severity", ["(all)", "high", "medium"])

    params = {}
    if anomaly_type != "(all)":
        params["anomaly_type"] = anomaly_type
    if severity != "(all)":
        params["severity"] = severity

    try:
        data = _get("/anomalies", **params)
    except requests.RequestException as exc:
        st.error(f"Request to the API failed: {exc}")
    else:
        st.metric("Flagged tickets", data["count"])
        if data["anomalies"]:
            flat = [
                {"ticket_id": a["ticket_id"], "type": a["anomaly_type"], "severity": a["severity"], "reason": a["reason"]}
                for a in data["anomalies"]
            ]
            st.dataframe(pd.DataFrame(flat), use_container_width=True)
        else:
            st.info("No anomalies match these filters.")

with tab_overview:
    st.subheader("Dataset overview")
    try:
        stats = _get("/stats")
    except requests.RequestException as exc:
        st.error(f"Request to the API failed: {exc}")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Total tickets", stats["total_tickets"])
        c2.metric("Avg. resolution time (hrs)", stats["avg_resolution_time_hrs"])
        c3.metric("Avg. customer rating", stats["avg_customer_rating"])

        colA, colB, colC = st.columns(3)
        with colA:
            st.write("By status")
            st.bar_chart(pd.Series(stats["by_status"]))
        with colB:
            st.write("By priority")
            st.bar_chart(pd.Series(stats["by_priority"]))
        with colC:
            st.write("By category")
            st.bar_chart(pd.Series(stats["by_category"]))

        st.write("Average rating by agent")
        st.bar_chart(pd.Series(stats["avg_rating_by_agent"]))
