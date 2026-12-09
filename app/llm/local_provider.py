"""Default LLM provider: a small instruct model run locally via
transformers. Chosen because this project's network sandbox only
permits reaching huggingface.co -- so this is the only option that
needs no extra network allowance and no API key, while still satisfying
the assessment's "locally run model" allowance. Swap LOCAL_MODEL_NAME
for a larger model (e.g. Qwen2.5-1.5B-Instruct) for better accuracy if
more RAM/CPU time is available.
"""
import threading

from app import config
from app.llm.base import LLMProvider

_lock = threading.Lock()
_tokenizer = None
_model = None


def _load():
    global _tokenizer, _model
    if _model is not None:
        return
    with _lock:
        if _model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        _tokenizer = AutoTokenizer.from_pretrained(config.LOCAL_MODEL_NAME)
        _model = AutoModelForCausalLM.from_pretrained(config.LOCAL_MODEL_NAME, torch_dtype=torch.float32)
        _model.eval()


class LocalTransformersProvider(LLMProvider):
    def __init__(self):
        _load()

    def complete(self, system_prompt: str, user_prompt: str, max_new_tokens: int = 256) -> str:
        import torch

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        encoded = _tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        with torch.no_grad():
            output_ids = _model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=_tokenizer.eos_token_id,
            )
        prompt_len = encoded["input_ids"].shape[1]
        new_tokens = output_ids[0][prompt_len:]
        return _tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
