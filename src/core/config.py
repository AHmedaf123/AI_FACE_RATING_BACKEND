from pydantic_settings import BaseSettings
import os

class Settings(BaseSettings):
    # App Configuration
    APP_NAME: str = "AI Face Rating Backend"
    VERSION: str = "1.0.0"
    DEBUG: bool = True
    ENVIRONMENT: str = "development"
    
    # API Configuration
    OPENROUTER_API_KEY: str | None = None
    OPENROUTER_API_URL: str = "https://openrouter.ai/api/v1/chat/completions"
    OPENROUTER_MODEL: str = "openrouter/sonoma-sky-alpha"
    
    # Security
    SECRET_KEY: str = "your-secret-key-change-in-production"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30
    ALLOWED_HOSTS: list[str] = ["*"]
    
    # File Storage
    IMAGE_UPLOAD_DIR: str = "data/uploads/images"
    AUDIO_UPLOAD_DIR: str = "data/uploads/audio"
    MAX_IMAGE_SIZE_MB: int = 10
    MAX_AUDIO_SIZE_MB: int = 5
    
    # Logging
    LOG_LEVEL: str = "INFO"
    LOG_FILE: str = "data/logs/app.log"
    
    # Rate Limiting
    RATE_LIMIT_PER_MINUTE: int = 60
    
    # Monitoring
    SENTRY_DSN: str | None = None
    
    # LLM Configuration
    LLM_TIMEOUT: float = 30.0
    LLM_RETRY_ATTEMPTS: int = 3
    
    
    @property
    def is_production(self) -> bool:
        return self.ENVIRONMENT == "production"
    
    model_config = {"env_file": ".env", "extra": "allow"}

settings = Settings()