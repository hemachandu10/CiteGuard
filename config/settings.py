"""Settings loaded from the project environment."""

import os
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

APP_NAME = "CiteGuard"
ENVIRONMENT = os.getenv("CITEGUARD_ENV", "development")
DATA_DIR = PROJECT_ROOT / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
PROCESSED_DIR = DATA_DIR / "processed"
CHECKPOINT_DIR = DATA_DIR / "checkpoints"
LLM_PROVIDER = os.getenv("CITEGUARD_LLM_PROVIDER", "openai")
LLM_MODEL = os.getenv("CITEGUARD_LLM_MODEL", "gpt-4o-mini")
