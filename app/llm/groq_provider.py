"""Optional provider: Groq's free-tier API (fast hosted Llama models).
Not reachable from the network-restricted sandbox this project was
built in (only huggingface.co is allowlisted there), so it is untested
in this environment -- but it's a drop-in swap: set LLM_PROVIDER=groq
and GROQ_API_KEY wherever outbound access to api.groq.com is available.
"""
import json
import urllib.error
import urllib.request

from app import config
from app.llm.base import LLMProvider

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"


class GroqProvider(LLMProvider):
    def __init__(self):
        if not config.GROQ_API_KEY:
            raise RuntimeError("GROQ_API_KEY is not set.")

    def complete(self, system_prompt: str, user_prompt: str, max_new_tokens: int = 256) -> str:
        payload = json.dumps({
            "model": config.GROQ_MODEL,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": max_new_tokens,
            "temperature": 0,
        }).encode()

        req = urllib.request.Request(
            GROQ_URL,
            data=payload,
            headers={
                "Authorization": f"Bearer {config.GROQ_API_KEY}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                body = json.loads(resp.read())
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Groq API request failed: {exc}") from exc

        return body["choices"][0]["message"]["content"].strip()
