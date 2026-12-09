from pathlib import Path

from agents.order_service import RefundConfirmation as RefundConfirmation
from agents.order_service import RefundRequest as RefundRequest


BASE_DIR = Path(__file__).resolve().parents[2]
DB_PATH = BASE_DIR / "data" / "shop.db"

SYSTEM_PROMPT = (BASE_DIR / 'agents/main_agent/prompts/system_prompt.md').read_text(encoding="utf-8")
COURSES_INSTRUCTIONS = (BASE_DIR / 'info/courses.md').read_text(encoding="utf-8")
