"""Application configuration settings."""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or defaults."""

    app_name: str = "Healthcare Report Explainer Agent"
    references_dir: Path = BASE_DIR / "data" / "trusted_references"
    samples_dir: Path = BASE_DIR / "data" / "samples"
    max_upload_bytes: int = 10 * 1024 * 1024  # 10 MB
    rag_top_k: int = 4

    # Optional LLM enhancement (falls back to grounded deterministic synthesis when unset)
    llm_provider: str = "auto"  # auto | openai | anthropic | deterministic
    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"
    anthropic_api_key: str | None = None
    anthropic_model: str = "claude-3-5-sonnet-latest"

    model_config = SettingsConfigDict(
        env_prefix="HRE_",
        env_file=".env",
        extra="ignore",
    )


settings = Settings()
