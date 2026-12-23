import os
from dataclasses import dataclass, field


def _env_int(name: str, default: int) -> int:
    return int(os.getenv(name, default))


def _env_float(name: str, default: float) -> float:
    return float(os.getenv(name, default))


@dataclass
class Settings:
    """Pipeline settings. Every value can be overridden with an environment variable."""

    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    )
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "openai/gpt-oss-20b"))
    # Chunk sizes are in characters. See eval/retrieval_results.md for how these defaults were chosen.
    chunk_size: int = field(default_factory=lambda: _env_int("CHUNK_SIZE", 300))
    chunk_overlap: int = field(default_factory=lambda: _env_int("CHUNK_OVERLAP", 45))
    top_k: int = field(default_factory=lambda: _env_int("TOP_K", 4))
    # Chunks below this cosine similarity are ignored. If none are left, the system refuses.
    min_relevance: float = field(default_factory=lambda: _env_float("MIN_RELEVANCE", 0.3))
