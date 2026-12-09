"""Optional provider: Hugging Face Inference API (hosted, free tier with
a token). Useful if you want a bigger model than fits comfortably for
local CPU inference, while staying within the huggingface.co network
allowance. Set LLM_PROVIDER=hf_inference and HF_API_TOKEN.
"""
import json
import urllib.error
import urllib.request

from app import config
from app.llm.base import LLMProvider

HF_ROUTER_URL = "https://router.huggingface.co/v1/chat/completions"


class HFInferenceProvider(LLMProvider):
    def __init__(self):
        if not config.HF_API_TOKEN:
            raise RuntimeError("HF_API_TOKEN is not set.")

    def complete(self, system_prompt: str, user_prompt: str, max_new_tokens: int = 256) -> str:
        payload = json.dumps({
            "model": config.HF_INFERENCE_MODEL,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": max_new_tokens,
            "temperature": 0,
        }).encode()

        req = urllib.request.Request(
            HF_ROUTER_URL,
            data=payload,
            headers={
                "Authorization": f"Bearer {config.HF_API_TOKEN}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                body = json.loads(resp.read())
        except urllib.error.URLError as exc:
            raise RuntimeError(f"HF Inference API request failed: {exc}") from exc

        return body["choices"][0]["message"]["content"].strip()
