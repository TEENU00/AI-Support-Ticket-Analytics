from app import config
from app.llm.base import LLMProvider


def get_provider() -> LLMProvider:
    """Provider factory. Default is a small locally-run HF model (no API
    key, no network beyond the one-time weight download from
    huggingface.co). Groq / HF Inference API are supported as drop-in
    alternatives for anyone running this outside a network-restricted
    sandbox and wanting a bigger/faster model -- see README "Swapping the
    LLM provider"."""
    if config.LLM_PROVIDER == "local":
        from app.llm.local_provider import LocalTransformersProvider
        return LocalTransformersProvider()
    if config.LLM_PROVIDER == "groq":
        from app.llm.groq_provider import GroqProvider
        return GroqProvider()
    if config.LLM_PROVIDER == "hf_inference":
        from app.llm.hf_inference_provider import HFInferenceProvider
        return HFInferenceProvider()
    raise ValueError(f"Unknown LLM_PROVIDER: {config.LLM_PROVIDER}")
