"""
Centralized, validated configuration. Fails fast at startup instead of
throwing confusing errors mid-interview if a key is missing/misconfigured.
"""
from functools import lru_cache
from pathlib import Path
from typing import List, Optional

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_ENV_FILE = _PROJECT_ROOT / ".env"


class Settings(BaseSettings):
    # Absolute path — this was the source of the "keeps asking for the Groq
    # key" bug: a relative ".env" only resolves if the process happens to be
    # launched with cwd == project root. uvicorn/streamlit/docker frequently
    # aren't. Resolving relative to this file's location makes env loading
    # work identically regardless of where the command is run from.
    model_config = SettingsConfigDict(env_file=str(_ENV_FILE), env_file_encoding="utf-8", extra="ignore")

    # LLM
    LLM_PROVIDER: str = "groq"
    LLM_FALLBACK_PROVIDER: Optional[str] = "gemini"

    GROQ_API_KEY: Optional[str] = None
    GROQ_MODEL: str = "groq/llama-3.3-70b-versatile"

    GEMINI_API_KEY: Optional[str] = None
    GEMINI_MODEL: str = "gemini/gemini-2.0-flash"

    ANTHROPIC_API_KEY: Optional[str] = None
    ANTHROPIC_MODEL: str = "claude-sonnet-4-6"

    # Search (Tavily - permanently free tier, built for AI agents)
    TAVILY_API_KEY: Optional[str] = None

    # Auth — replaces the old single shared APP_API_KEY design. That design
    # meant one leaked key granted access to every user's interviews with
    # no isolation. JWT_SECRET_KEY signs per-user session tokens instead.
    JWT_SECRET_KEY: str = "change_me_to_a_long_random_string"
    JWT_EXPIRE_MINUTES: int = 60 * 24 * 7  # 7 days
    MIN_PASSWORD_LENGTH: int = 8

    ALLOWED_ORIGINS: str = "http://localhost:8501"
    RATE_LIMIT_PER_MINUTE: int = 20
    MAX_UPLOAD_MB: int = 5

    # Storage
    WEAVIATE_HOST: str = "localhost"
    WEAVIATE_PORT: int = 8080
    SQLITE_CHECKPOINT_PATH: str = str(_PROJECT_ROOT / "data" / "checkpoints.sqlite")
    DATABASE_URL: str = f"sqlite:///{_PROJECT_ROOT / 'data' / 'app.db'}"
    LOG_LEVEL: str = "INFO"

    @field_validator("LLM_PROVIDER", "LLM_FALLBACK_PROVIDER")
    @classmethod
    def _valid_provider(cls, v):
        if v is None:
            return v
        allowed = {"groq", "gemini", "anthropic"}
        if v not in allowed:
            raise ValueError(f"provider must be one of {allowed}, got {v!r}")
        return v

    @property
    def allowed_origins_list(self) -> List[str]:
        return [o.strip() for o in self.ALLOWED_ORIGINS.split(",") if o.strip()]

    @property
    def using_default_jwt_secret(self) -> bool:
        return self.JWT_SECRET_KEY == "change_me_to_a_long_random_string"

    def provider_key_present(self, provider: str) -> bool:
        return bool(
            {
                "groq": self.GROQ_API_KEY,
                "gemini": self.GEMINI_API_KEY,
                "anthropic": self.ANTHROPIC_API_KEY,
            }.get(provider)
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
