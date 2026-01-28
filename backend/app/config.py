"""Configuration management for the biometric identity system."""
import os
from pathlib import Path
from typing import Optional

try:
    from pydantic_settings import BaseSettings
except ImportError:
    # Fallback for older pydantic versions
    from pydantic import BaseSettings


class Settings(BaseSettings):
    """Application settings."""
    
    # Server
    host: str = "0.0.0.0"
    port: int = 8001  # Backend runs on 8001, proxied through Next.js on 8000
    
    # Identity
    identity_expiry_days: int = 30
    max_payment_amount: int = 100000
    
    # Thresholds
    identity_score_approve: float = 0.95
    identity_score_retry_min: float = 0.90
    identity_score_retry_max: float = 0.95
    
    # External APIs
    anti_spoof_api_url: Optional[str] = None
    deepfake_api_url: Optional[str] = None
    anti_spoof_api_key: Optional[str] = None
    deepfake_api_key: Optional[str] = None
    
    # Storage
    identity_storage_path: Path = Path("./storage/identities")
    
    # ASR (Whisper)
    whisper_model_name: str = "base"  # Options: tiny, base, small, medium, large
    
    # Logging
    log_level: str = "INFO"
    
    class Config:
        env_file = ".env"
        case_sensitive = False


settings = Settings()

# Ensure storage directory exists
settings.identity_storage_path.mkdir(parents=True, exist_ok=True)
