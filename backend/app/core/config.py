from functools import lru_cache
from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]
PROJECT_DIR = BACKEND_DIR.parent


class Settings(BaseSettings):
    app_name: str = "Prepwise API"
    database_url: str = "sqlite:///./data/interview_prep.db"
    cors_origins: str = "http://localhost:3000"
    upload_dir: Path = Path("./data/uploads")
    books_dir: Path = PROJECT_DIR / "Books"
    chroma_dir: Path = Path("./data/chroma")
    embedding_model_dir: Path = Path("./data/embedding_model")
    rag_chunk_size: int = Field(default=1000, ge=100, le=10000)
    rag_chunk_overlap: int = Field(default=150, ge=0, le=9999)
    rag_default_top_k: int = Field(default=5, ge=1, le=20)
    rag_min_relevance_score: float = Field(default=0.35, ge=0, le=1)
    rag_min_resume_relevance_score: float = Field(default=0.20, ge=0, le=1)
    llm_provider: str = "ollama"
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "llama3.2"
    llm_timeout_seconds: float = Field(default=90, ge=1, le=300)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    @model_validator(mode="after")
    def validate_rag_chunking(self):
        if self.rag_chunk_overlap >= self.rag_chunk_size:
            raise ValueError("RAG_CHUNK_OVERLAP must be smaller than RAG_CHUNK_SIZE.")
        return self

    @property
    def allowed_origins(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
