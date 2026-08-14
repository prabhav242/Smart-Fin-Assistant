"""
Shared LLM client — thin wrapper so every module calls Groq the same way.
"""
import os
from groq import Groq

_client = None


def get_client() -> Groq:
    global _client
    if _client is None:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "GROQ_API_KEY not set. Make sure .env has your key and it's being loaded."
            )
        _client = Groq(api_key=api_key)
    return _client


def complete(prompt: str, model: str = "qwen/qwen3.6-27b", temperature: float = 0.0) -> str:
    """Single-turn completion helper used across the whole pipeline."""
    client = get_client()
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        reasoning_effort="none",   # fully disables reasoning-token overhead, closer to old llama-3.1-8b-instant behavior
    )
    return response.choices[0].message.content.strip()