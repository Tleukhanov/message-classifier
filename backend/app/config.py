from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    app_name: str = "message-classifier"
    app_env: str = "development"
    log_level: str = "INFO"
    database_url: str = "sqlite:///./data/message_classifier.db"
    model_dir: str = "data/models"
    model_version: str = "v1"

    class Config:
        env_file = ".env"


settings = Settings()