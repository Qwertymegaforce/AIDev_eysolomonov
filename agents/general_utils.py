import os
from pathlib import Path
from dotenv import load_dotenv


def load_model_env_details() -> tuple[str, str, str]:
    ROOT_DIR = Path(__file__).resolve().parents[1]

    load_dotenv(ROOT_DIR / ".env")

    api_key = os.getenv("LLM_API_KEY")
    base_url = os.getenv("LLM_BASE_URL")
    model_name = os.getenv("LLM_MODEL")

    if not all([api_key, base_url, model_name]):
        raise ValueError("Не все переменные LLM загружены из .env")

    return api_key, base_url, model_name # type:ignore