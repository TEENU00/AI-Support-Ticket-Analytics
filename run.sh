#!/usr/bin/env bash
# Single-command start without Docker: runs the API and the UI together.
# Usage: ./run.sh
set -euo pipefail
cd "$(dirname "$0")"

trap 'kill $(jobs -p) 2>/dev/null' EXIT

uvicorn app.main:app --host 0.0.0.0 --port 8000 &
API_PID=$!

echo "Waiting for the API to come up..."
for _ in $(seq 1 60); do
  if curl -sf http://localhost:8000/health >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

API_BASE_URL="http://localhost:8000" streamlit run ui/streamlit_app.py --server.port 8501 &
UI_PID=$!

echo "API:  http://localhost:8000/docs"
echo "UI:   http://localhost:8501"
wait $API_PID $UI_PID
