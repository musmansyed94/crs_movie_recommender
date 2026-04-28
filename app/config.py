from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "movie-crs-rag"
    environment: str = "development"
    log_level: str = "INFO"
    log_file_path: Path | None = Field(default=Path("logs/app.log"))

    raw_data_dir: Path = Field(default=Path("data/raw"))
    processed_data_dir: Path = Field(default=Path("data/processed"))
    index_dir: Path = Field(default=Path("data/index"))
    retrieval_docs_path: Path = Field(default=Path("data/processed/retrieval_documents.jsonl"))
    movies_path: Path = Field(default=Path("data/processed/movies.jsonl"))
    users_path: Path = Field(default=Path("data/processed/users.jsonl"))
    evaluation_path: Path = Field(default=Path("data/processed/evaluation_dataset.jsonl"))
    feedback_path: Path = Field(default=Path("data/feedback/feedback.jsonl"))
    scorer_config_path: Path = Field(default=Path("data/config/scorer_weights.json"))

    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    top_k: int = 12
    rerank_k: int = 5
    session_max_turns: int = 10
    default_session_id: str = "YOUR_SESSION_ID"

    current_intent_weight: float = 0.6
    retrieval_relevance_weight: float = 0.3
    history_personalization_weight: float = 0.1
    sparse_retrieval_weight: float = 0.35
    dense_retrieval_weight: float = 0.65
    negative_tag_penalty: float = 0.2

    redis_url: str | None = None
    session_backend: str = "memory"

    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"
    langfuse_enabled: bool = False


settings = Settings()
