"""Shared paths, table URIs, and token resolution for the SEO Recovery Project."""

from pathlib import Path
import getpass
import os

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR = PROJECT_ROOT / "models"
DOCS_DIR = PROJECT_ROOT / "docs"

HF_RELEASE_ROOT = "hf://datasets/FlyRank/internship-warehouse"

WAREHOUSE_TABLES = {
    "dim_clients": f"read_parquet('{HF_RELEASE_ROOT}/dim_clients.parquet')",
    "dim_content": f"read_parquet('{HF_RELEASE_ROOT}/dim_content.parquet')",
    "fact_daily": f"read_parquet('{HF_RELEASE_ROOT}/fact_content_daily_performance/**/*.parquet')",
    "fact_daily_sample": f"read_parquet('{HF_RELEASE_ROOT}/fact_content_daily_performance_sample.parquet')",
    "fact_query_90d": f"read_parquet('{HF_RELEASE_ROOT}/fact_content_query_90d.parquet')",
}


def ensure_project_dirs() -> None:
    """Create standard output and processed data directories if missing."""
    for directory in (DATA_PROCESSED_DIR, OUTPUTS_DIR, MODELS_DIR, DOCS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def get_hf_token(allow_prompt: bool = True) -> str:
    """Resolve Hugging Face token from .env, environment, HF cache, or prompt."""
    load_dotenv(PROJECT_ROOT / ".env")
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")

    if not token:
        try:
            from huggingface_hub import get_token

            token = get_token()
        except Exception:
            token = None

    if not token and allow_prompt:
        token = getpass.getpass("Paste your Hugging Face READ token (hf_...): ").strip()

    if not token:
        raise RuntimeError(
            "HF_TOKEN not found. Add HF_TOKEN=hf_... to .env or set the HF_TOKEN environment variable."
        )
    return token
