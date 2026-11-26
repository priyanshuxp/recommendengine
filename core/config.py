from pathlib import Path
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    ENV: str = "development"
    DEBUG: bool = True
    PORT: int = 8000
    HOST: str = "0.0.0.0"

    # Base directory paths
    BASE_DIR: Path = Path(__file__).resolve().parent.parent
    DATA_DIR: Path = (
        Path(__file__).resolve().parent.parent / "data" / "synthetic"
        if (Path(__file__).resolve().parent.parent / "data" / "synthetic").exists()
        else Path(__file__).resolve().parent.parent / "data" / "raw"
    )
    RAW_DATA_DIR: Path = Path(__file__).resolve().parent.parent / "data" / "raw"
    SYNTHETIC_DATA_DIR: Path = Path(__file__).resolve().parent.parent / "data" / "synthetic"
    MODELS_DIR: Path = Path(__file__).resolve().parent.parent / "models"
    CURRENT_MODEL_POINTER: str = "models/current_model.json"

    # Database & Cache
    DATABASE_URL: str = "sqlite:///./data/vendokit.db"
    REDIS_URL: str = "redis://localhost:6379/0"
    REDIS_ENABLED: bool = False
    CACHE_TTL_SECONDS: int = 3600

    # Recommendation Engine Hyperparameters
    IMPULSE_PRICE_RATIO: float = 0.35
    IMPULSE_PRICE_MIN_FLOOR: float = 1500.0
    MIN_SUPPORT: float = 0.005
    MIN_CONFIDENCE: float = 0.05
    MIN_LIFT: float = 1.05

    # Tenant Eligibility Thresholds for Cross-Tenant Knowledge
    MIN_TENANT_CUSTOMERS: int = 100
    MIN_TENANT_ORDERS: int = 500
    MIN_TENANT_PRODUCTS: int = 20
    TENANT_SIMILARITY_THRESHOLD: float = 0.35

    # Cold-Start Transition Thresholds (order counts)
    COLD_START_TIER_1_ORDERS: int = 100
    COLD_START_TIER_2_ORDERS: int = 500
    COLD_START_TIER_3_ORDERS: int = 2000

    # Cold-Start Weights (Cross-tenant weight per tier, own weight is 1.0 - cross)
    COLD_START_TIER_1_CROSS_WEIGHT: float = 0.80
    COLD_START_TIER_2_CROSS_WEIGHT: float = 0.50
    COLD_START_TIER_3_CROSS_WEIGHT: float = 0.20
    COLD_START_TIER_4_CROSS_WEIGHT: float = 0.00

    model_config = SettingsConfigDict(
        env_file=str(Path(__file__).resolve().parent.parent / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
