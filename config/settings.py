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
CACHE_DIR = DATA_DIR / "cache"
BENCHMARKS_DIR = DATA_DIR / "benchmarks"
EVALUATION_DIR = DATA_DIR / "evaluation"
REFERENCE_PDFS_DIR = DATA_DIR / "reference_pdfs"

LLM_PROVIDER = os.getenv("CITEGUARD_LLM_PROVIDER", "none")
LLM_MODEL = os.getenv("CITEGUARD_LLM_MODEL", "openai/gpt-oss-20b")
FALLBACK_PROVIDERS = os.getenv("CITEGUARD_FALLBACK_PROVIDERS", "")
