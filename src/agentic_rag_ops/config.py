from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    google_api_key: str = ""
    llm_model: str = "gemini-3.5-flash-lite"
    embed_model: str = "BAAI/bge-small-en-v1.5"
    rerank_model: str = "BAAI/bge-reranker-base"

    # Checkpointer backend: "sqlite" | "postgres" | "memory"
    checkpointer_backend: Literal["sqlite", "postgres", "memory"] = "sqlite"
    checkpoint_db_uri: str = "checkpoints.sqlite"

    # Retrieval & Semantic Cache thresholds
    cache_similarity_threshold: float = 0.90
    top_k_retrieval: int = 3
    candidate_pool_size: int = 8

    # CI/CD Quality Gate thresholds
    min_faithfulness: float = 0.85
    min_context_precision: float = 0.80

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
