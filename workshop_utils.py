from pathlib import Path
import os
import sys

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")


def data_path(filename: str) -> Path:
    return PROJECT_ROOT / "data" / filename


def evaluation_data_path(filename: str) -> Path:
    return PROJECT_ROOT / "modules" / "5_evaluation" / filename


def require_openrouter_key() -> str:
    key = os.getenv("OPENROUTER_API_KEY")
    if not key or key == "your_openrouter_api_key_here":
        print(
            "ERROR: OPENROUTER_API_KEY is not configured.\n"
            "Create a .env file from .env.example and set a valid OpenRouter API key.",
            file=sys.stderr,
        )
        raise SystemExit(2)
    return key
