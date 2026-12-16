from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    google_api_key: str = ""
    llm_model: str = "gemini-2.5-flash"
    embed_model: str = "BAAI/bge-small-en-v1.5"
    rerank_model: str = "BAAI/bge-reranker-base"

    # Retrieval & Semantic Cache thresholds
    cache_similarity_threshold: float = 0.90
    top_k_retrieval: int = 3
    candidate_pool_size: int = 8

    # CI/CD Quality Gate thresholds
    min_faithfulness: float = 0.85
    min_context_precision: float = 0.80

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
