import os
from pathlib import Path
from pydantic import BaseSettings, Field

class Settings(BaseSettings):
    """
    Application configuration using Pydantic BaseSettings.
    Reads from environment variables or defaults.
    """
    # Paths
    BASE_DIR: Path = Path(__file__).resolve().parent.parent.parent
    DATA_DIR: Path = Field(default_factory=lambda: Path(os.getenv("DATA_DIR", "data")))
    
    # Feature Engineering
    MIN_LOOKBACK_WEEKS: int = 12
    
    # Model
    N_ESTIMATORS: int = 8
    
    # File names (can be overridden)
    # Assuming these are relative to DATA_DIR
    FILE_SALES: str = "Week 0 - 2024-04-08 - Sales.csv"
    FILE_STOCK: str = "Week 0 - In Stock.csv"
    FILE_MASTER: str = "Week 0 - Master.csv"
    FILE_TEMPLATE: str = "Week 0 - Submission Template.csv"

    class Config:
        env_prefix = "TABPFN_"
        case_sensitive = True

settings = Settings()
