import os

from langchain_core.language_models import BaseChatModel


def get_llm(model: str, temperature: float = 0.0) -> BaseChatModel:
    from langchain_groq import ChatGroq

    if not os.getenv("GROQ_API_KEY"):
        raise RuntimeError("GROQ_API_KEY is not set. Copy .env.example to .env and add your key.")
    kwargs = {}
    if model.startswith("openai/gpt-oss"):
        # Reasoning models think before answering. Low effort is enough for
        # grounded Q&A and uses far fewer tokens (faster, fewer rate limits).
        kwargs["reasoning_effort"] = "low"
    return ChatGroq(model=model, temperature=temperature, **kwargs)
