"""Central configuration, read from environment variables so the system
can be reconfigured without touching code (e.g. swapping the LLM model
or pointing at a different dataset)."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# huggingface_hub's "Xet" fast-transfer backend talks to a separate CDN
# host that isn't always reachable (e.g. network policies that only
# allowlist huggingface.co itself). Disabling it just falls back to
# plain HTTPS downloads from huggingface.co -- slower, never broken.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

DATA_CSV_PATH = Path(os.environ.get("DATA_CSV_PATH", BASE_DIR / "data" / "support_tickets.csv"))
SQLITE_PATH = Path(os.environ.get("SQLITE_PATH", BASE_DIR / "data" / "tickets.db"))

# "Now" for relative-time questions ("today", "this week") and for the
# unresolved-ticket-age anomaly rule. The sample dataset is historical
# (Jan-Mar 2024), so anchoring to wall-clock time would make every
# relative-time query return nothing. We anchor to the latest timestamp
# in the dataset instead, which is the only definition of "now" that
# makes the sample data meaningful. Override with REFERENCE_TIME
# (ISO format) to pin it explicitly, e.g. for tests.
REFERENCE_TIME_OVERRIDE = os.environ.get("REFERENCE_TIME")

# LLM provider selection. "local" (default) runs a small instruct model
# on-device via transformers -- no API key, no outbound network beyond
# the one-time model download from huggingface.co, which fits this
# deployment's zero-cost / free-tier constraint and the sandboxed
# network policy this project was built under (only huggingface.co is
# reachable). Swap in "groq" or "hf_inference" if a wider network/API
# key is available -- see app/llm/__init__.py.
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "local")
LOCAL_MODEL_NAME = os.environ.get("LOCAL_MODEL_NAME", "Qwen/Qwen2.5-0.5B-Instruct")

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant")

HF_API_TOKEN = os.environ.get("HF_API_TOKEN")
HF_INFERENCE_MODEL = os.environ.get("HF_INFERENCE_MODEL", "Qwen/Qwen2.5-7B-Instruct")

MAX_RESULT_ROWS = int(os.environ.get("MAX_RESULT_ROWS", "200"))
