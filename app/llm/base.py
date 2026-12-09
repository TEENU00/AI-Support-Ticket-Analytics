from abc import ABC, abstractmethod


class LLMProvider(ABC):
    """Minimal interface every LLM backend implements, so app/nlq.py does
    not care whether it's talking to a local model, Groq, or HF
    Inference API."""

    @abstractmethod
    def complete(self, system_prompt: str, user_prompt: str, max_new_tokens: int = 256) -> str:
        """Return the raw text completion for a single-turn chat exchange."""
        raise NotImplementedError
