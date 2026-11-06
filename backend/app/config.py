from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "message-classifier"
    app_env: str = "development"
    log_level: str = "INFO"
    database_url: str = "sqlite:///./data/message_classifier.db"
    model_dir: str = "data/models"
    model_version: str = "v2"
    database_path: str = "backend/data/message_classifier.db"

    # LLM explanation layer. Empty API key keeps the deterministic fallback.
    llm_enabled: bool = True
    llm_provider: str = "openai_compatible"
    llm_api_key: str = ""
    llm_model: str = "openai/gpt-4o-mini"
    llm_base_url: str = "https://openrouter.ai/api/v1"
    llm_timeout_seconds: float = 20.0
    llm_max_retries: int = 1
    llm_temperature: float = 0.2
    llm_max_output_tokens: int = 600


settings = Settings()
